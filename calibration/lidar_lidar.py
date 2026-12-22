"""Targetless LiDAR-to-LiDAR extrinsic calibration (Velodyne VLP-32C <-> Ouster OS1).

Uses multi-frame voxel-downsampled, planarity-weighted, Cauchy-robust Point-to-Plane ICP
optimized on the SE(3) Lie algebra. Automatically detects inverted initial transforms
(such as the double-inversion bug in RELLIS-3D ``utils/lidar2img.ipynb``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import (
    invert_se3,
    se3_error,
    se3_exp,
    se3_to_summary,
    transform_points,
)


PathLike = Union[str, Path]


@dataclass
class LidarLidarResult:
    """Output of Velodyne-to-Ouster (or generic LiDAR-to-LiDAR) calibration."""

    T_target_source: np.ndarray  # 4x4 SE(3), e.g. T_os1_vel
    T_init_used: np.ndarray
    inverted_init_detected: bool
    initial_median_p2p_m: float
    final_median_p2p_m: float
    initial_median_p2pl_m: float
    final_median_p2pl_m: float
    final_rmse_p2pl_m: float
    inlier_ratio: float
    iterations: int
    delta_from_init: Dict[str, object]

    def summary(self) -> Dict[str, object]:
        return {
            "T_target_source": se3_to_summary(self.T_target_source),
            "inverted_init_detected": self.inverted_init_detected,
            "initial_median_p2p_m": round(self.initial_median_p2p_m, 5),
            "final_median_p2p_m": round(self.final_median_p2p_m, 5),
            "initial_median_p2pl_m": round(self.initial_median_p2pl_m, 5),
            "final_median_p2pl_m": round(self.final_median_p2pl_m, 5),
            "final_rmse_p2pl_m": round(self.final_rmse_p2pl_m, 5),
            "inlier_ratio": round(self.inlier_ratio, 4),
            "iterations": self.iterations,
            "delta_from_init": self.delta_from_init,
        }


def voxel_downsample(
    points: np.ndarray,
    voxel_size: float = 0.2,
    min_range: float = 1.5,
    max_range: float = 45.0,
) -> np.ndarray:
    """Range-filter and centroid-average voxel downsample an (N, >=3) point cloud."""
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    r2 = np.sum(pts * pts, axis=1)
    mask = (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
    pts = pts[mask]
    if pts.shape[0] == 0 or voxel_size <= 0.0:
        return pts

    coords = np.floor(pts / voxel_size).astype(np.int64)
    # Pack 3D voxel keys into structured array for fast unique grouping
    shifted = coords - coords.min(axis=0)
    dims = shifted.max(axis=0) + 1
    keys = shifted[:, 0] + dims[0] * (shifted[:, 1] + dims[1] * shifted[:, 2])
    order = np.argsort(keys)
    keys_sorted = keys[order]
    pts_sorted = pts[order]

    _, idx_start, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    sums = np.add.reduceat(pts_sorted, idx_start, axis=0)
    return sums / counts[:, None]


def estimate_normals_and_planarity(
    points: np.ndarray,
    k_neighbors: int = 12,
    max_radius: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate unit surface normals and planarity weights via local PCA.

    Returns:
        normals: (N, 3) unit vectors
        planarity: (N,) in [0, 1], high on planar surfaces (ground, walls, trunks)
        valid: (N,) bool mask where neighborhood fit succeeded
    """
    n = points.shape[0]
    normals = np.zeros((n, 3), dtype=np.float64)
    planarity = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    if n < k_neighbors:
        return normals, planarity, valid

    tree = cKDTree(points)
    k_eff = min(k_neighbors, n)
    dists, idxs = tree.query(points, k=k_eff, workers=-1)
    if k_eff == 1:
        return normals, planarity, valid

    valid_radius = dists[:, -1] <= max_radius
    valid_ids = np.where(valid_radius)[0]
    if valid_ids.size == 0:
        return normals, planarity, valid

    nbrs = points[idxs[valid_ids]]  # (M, k, 3)
    means = np.mean(nbrs, axis=1, keepdims=True)
    centered = nbrs - means
    cov = np.einsum("mki,mkj->mij", centered, centered) / float(k_eff)

    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending: l0 <= l1 <= l2
    l0 = np.maximum(eigvals[:, 0], 0.0)
    l1 = np.maximum(eigvals[:, 1], 1e-12)
    l2 = np.maximum(eigvals[:, 2], 1e-12)
    # Planarity = (l1 - l0) / l2; also keep cylindrical/edge structures with moderate weight
    plan = np.clip((l1 - l0) / l2, 0.0, 1.0)
    # Reject isotropic foliage scatter where l0 / l2 > 0.25
    good = (l0 / l2) < 0.25

    n_vec = eigvecs[:, :, 0]
    # Orient consistently toward sensor origin
    dots = np.sum(n_vec * points[valid_ids], axis=1)
    n_vec[dots > 0] *= -1.0

    normals[valid_ids[good]] = n_vec[good]
    planarity[valid_ids[good]] = np.maximum(plan[good], 0.15)
    valid[valid_ids[good]] = True
    return normals, planarity, valid


def _evaluate_alignment(
    src_clouds: Sequence[np.ndarray],
    dst_data: Sequence[Tuple[np.ndarray, np.ndarray, cKDTree]],
    T: np.ndarray,
    max_corr_dist: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Compute (median_p2p, median_p2pl, rmse_p2pl, inlier_ratio) across frames."""
    p2p_list, p2pl_list = [], []
    total_pts = 0
    for src, (dst, dst_n, tree) in zip(src_clouds, dst_data):
        total_pts += src.shape[0]
        src_t = transform_points(T, src)
        dists, idxs = tree.query(src_t, k=1, distance_upper_bound=max_corr_dist, workers=-1)
        m = np.isfinite(dists)
        if not np.any(m):
            continue
        diff = src_t[m] - dst[idxs[m]]
        p2p_list.append(dists[m])
        p2pl_list.append(np.abs(np.sum(diff * dst_n[idxs[m]], axis=1)))

    if not p2p_list:
        return float("inf"), float("inf"), float("inf"), 0.0
    p2p = np.concatenate(p2p_list)
    p2pl = np.concatenate(p2pl_list)
    return (
        float(np.median(p2p)),
        float(np.median(p2pl)),
        float(np.sqrt(np.mean(p2pl * p2pl))),
        float(p2p.size / max(total_pts, 1)),
    )


def calibrate_lidar_to_lidar(
    source_clouds: Sequence[np.ndarray],
    target_clouds: Sequence[np.ndarray],
    T_init: np.ndarray,
    voxel_size: float = 0.20,
    min_range: float = 1.5,
    max_range: float = 45.0,
    corr_schedule: Sequence[Tuple[float, int]] = ((1.2, 12), (0.6, 15), (0.30, 20)),
    cauchy_scale: float = 0.12,
    auto_check_inverse: bool = True,
    lm_damping: float = 1e-4,
) -> LidarLidarResult:
    """Recover 6-DOF ``T_target_source`` via multi-frame robust Point-to-Plane ICP.

    Args:
        source_clouds: list of (M_k, 3+) clouds in source frame (e.g. Velodyne).
        target_clouds: list of (N_k, 3+) clouds in target frame (e.g. Ouster).
        T_init: initial 4x4 guess for ``T_target_source``.
        voxel_size: voxel grid resolution in meters.
        corr_schedule: list of ``(max_correspondence_dist_m, max_iters)`` stages.
        cauchy_scale: robust Cauchy kernel scale in meters.
        auto_check_inverse: if True, compare ``T_init`` vs ``invert_se3(T_init)``
            and pick whichever has lower initial residual.
    """
    if len(source_clouds) != len(target_clouds) or len(source_clouds) == 0:
        raise ValueError("source_clouds and target_clouds must be non-empty and same length.")

    src_ds: List[np.ndarray] = []
    dst_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, cKDTree]] = []

    for src_raw, dst_raw in zip(source_clouds, target_clouds):
        s = voxel_downsample(src_raw, voxel_size=voxel_size, min_range=min_range, max_range=max_range)
        d = voxel_downsample(dst_raw, voxel_size=voxel_size * 0.85, min_range=min_range, max_range=max_range)
        normals, planarity, valid = estimate_normals_and_planarity(d, k_neighbors=12, max_radius=max(1.0, voxel_size * 6.0))
        d_valid = d[valid]
        n_valid = normals[valid]
        p_valid = planarity[valid]
        if s.shape[0] < 20 or d_valid.shape[0] < 20:
            continue
        src_ds.append(s)
        dst_data.append((d_valid, n_valid, p_valid, cKDTree(d_valid)))

    if not src_ds:
        raise RuntimeError("No valid point-cloud pairs remained after voxel filtering and normal estimation.")

    eval_dst = [(d, n, tree) for d, n, _, tree in dst_data]

    T_cand = np.asarray(T_init, dtype=np.float64).copy()
    inverted_detected = False
    if auto_check_inverse:
        T_inv = invert_se3(T_cand)
        m_fwd, pl_fwd, _, inl_fwd = _evaluate_alignment(src_ds, eval_dst, T_cand, max_corr_dist=1.5)
        m_inv, pl_inv, _, inl_inv = _evaluate_alignment(src_ds, eval_dst, T_inv, max_corr_dist=1.5)
        # Prefer inverse if it has clearly smaller point-to-plane error and comparable/higher inliers
        if np.isfinite(pl_inv) and (
            (not np.isfinite(pl_fwd))
            or (pl_inv < 0.85 * pl_fwd and inl_inv >= 0.9 * inl_fwd)
        ):
            T_cand = T_inv
            inverted_detected = True

    T_start = T_cand.copy()
    init_p2p, init_p2pl, _, _ = _evaluate_alignment(src_ds, eval_dst, T_start, max_corr_dist=1.0)

    T = T_start.copy()
    total_iters = 0
    for max_dist, max_iters in corr_schedule:
        sigma2 = (cauchy_scale * max(1.0, max_dist / 0.5)) ** 2
        for _ in range(max_iters):
            H = np.zeros((6, 6), dtype=np.float64)
            g = np.zeros(6, dtype=np.float64)
            n_corr = 0

            for src, (dst, dst_n, dst_p, tree) in zip(src_ds, dst_data):
                src_t = transform_points(T, src)
                dists, idxs = tree.query(src_t, k=1, distance_upper_bound=max_dist, workers=-1)
                m = np.isfinite(dists)
                if np.count_nonzero(m) < 10:
                    continue
                p_s = src_t[m]
                q_d = dst[idxs[m]]
                n_d = dst_n[idxs[m]]
                w_plan = dst_p[idxs[m]]

                # Balance ground (|nz| > 0.85) vs non-ground so vertical structures strongly constrain X/Y/yaw
                is_ground = np.abs(n_d[:, 2]) > 0.85
                n_g = max(1, int(np.count_nonzero(is_ground)))
                n_ng = max(1, int(np.count_nonzero(~is_ground)))
                w_bal = np.where(is_ground, 1.0, min(4.0, float(n_g) / float(n_ng)))

                r = np.sum((p_s - q_d) * n_d, axis=1)  # signed point-to-plane residual
                w_robust = 1.0 / (1.0 + (r * r) / sigma2)
                w = w_plan * w_bal * w_robust

                # Jacobian of r = n^T (exp(delta) p_s - q_d) wrt delta = [rho, phi]:
                # d(exp(delta) p_s)/d(delta) = [I, -[p_s]_x]  =>  J_i = [n_i^T, (p_s x n_i)^T]
                J = np.empty((p_s.shape[0], 6), dtype=np.float64)
                J[:, :3] = n_d
                J[:, 3:] = np.cross(p_s, n_d)

                Jw = J * w[:, None]
                H += Jw.T @ J
                g += Jw.T @ r
                n_corr += p_s.shape[0]

            if n_corr < 12:
                break

            H_damped = H + lm_damping * (np.trace(H) / 6.0 + 1e-6) * np.eye(6)
            try:
                delta = -np.linalg.solve(H_damped, g)
            except np.linalg.LinAlgError:
                break

            T = se3_exp(delta) @ T
            total_iters += 1
            if np.linalg.norm(delta[:3]) < 1e-5 and np.linalg.norm(delta[3:]) < 1e-5:
                break

    fin_p2p, fin_p2pl, fin_rmse, fin_inl = _evaluate_alignment(
        src_ds, eval_dst, T, max_corr_dist=1.0
    )
    return LidarLidarResult(
        T_target_source=T,
        T_init_used=T_start,
        inverted_init_detected=inverted_detected,
        initial_median_p2p_m=init_p2p,
        final_median_p2p_m=fin_p2p,
        initial_median_p2pl_m=init_p2pl,
        final_median_p2pl_m=fin_p2pl,
        final_rmse_p2pl_m=fin_rmse,
        inlier_ratio=fin_inl,
        iterations=total_iters,
        delta_from_init=se3_error(T, T_start),
    )


def render_lidar_alignment_bev(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    T_target_source: np.ndarray,
    output_path: Optional[PathLike] = None,
    xy_range: float = 25.0,
    resolution: float = 0.05,
) -> np.ndarray:
    """Render bird's-eye view (BEV) overlay: target (Ouster)=green, transformed source (Velodyne)=red."""
    size = int(2.0 * xy_range / resolution)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    def _draw(pts: np.ndarray, color: Tuple[int, int, int]) -> None:
        pts = pts[:, :3]
        m = (
            (pts[:, 0] > -xy_range)
            & (pts[:, 0] < xy_range)
            & (pts[:, 1] > -xy_range)
            & (pts[:, 1] < xy_range)
            & (pts[:, 2] > -2.5)
            & (pts[:, 2] < 4.0)
        )
        p = pts[m]
        px = ((p[:, 0] + xy_range) / resolution).astype(np.int32)
        py = ((xy_range - p[:, 1]) / resolution).astype(np.int32)
        px = np.clip(px, 0, size - 1)
        py = np.clip(py, 0, size - 1)
        canvas[py, px] = np.maximum(canvas[py, px], np.array(color, dtype=np.uint8))

    _draw(target_pts, (0, 220, 0))  # green = target (Ouster)
    _draw(transform_points(T_target_source, source_pts), (0, 0, 240))  # red = source (Velodyne)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), canvas)
    return canvas
