"""Targetless LiDAR-to-Camera extrinsic (and optional intrinsic) calibration recovery.

Supports:
    1. Semantic-mask + semantic-boundary distance-transform alignment (ideal for
       RELLIS-3D sequences with 3D .label and 2D _label_id annotations).
    2. Label-free 3D depth-discontinuity edge to 2D image-edge distance-transform
       alignment (works on raw images, ROS bags, and Nerian stereo images).
    3. Hybrid mode combining both cues with coarse-to-fine optimization on SE(3).
    4. Optional 3D-to-3D stereo-triangulated point cloud registration to LiDAR
       for Nerian Karmin2 stereo-to-Ouster metric 6-DOF calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.optimize import minimize

from .geometry import (
    CameraModel,
    StereoModel,
    perturb_left,
    se3_error,
    se3_to_summary,
    transform_points,
)
from .io_rellis import RellisFrame
from .lidar_lidar import calibrate_lidar_to_lidar


PathLike = Union[str, Path]


# Per-class semantic localization weights for RELLIS-3D ontology
# High weight on compact/sharp-boundary classes; lower weight on broad amorphous terrain
RELLIS_SEMANTIC_WEIGHTS: Dict[int, float] = {
    17: 6.0,  # person
    5: 5.0,   # pole
    18: 4.5,  # fence
    27: 4.0,  # barrier
    8: 4.0,   # vehicle
    15: 3.5,  # log
    12: 3.0,  # building
    31: 2.5,  # puddle
    33: 2.0,  # mud
    4: 2.0,   # tree
    23: 1.5,  # concrete
    19: 1.0,  # bush
    3: 0.7,   # grass
}


@dataclass
class LidarCameraResult:
    """Output of targetless LiDAR-to-Camera calibration."""

    T_cam_lidar: np.ndarray  # 4x4 SE(3) mapping LiDAR points -> camera optical frame
    camera: CameraModel
    initial_loss: float
    final_loss: float
    initial_semantic_acc: Optional[float]
    final_semantic_acc: Optional[float]
    initial_edge_dist_px: Optional[float]
    final_edge_dist_px: Optional[float]
    delta_from_init: Dict[str, object]
    mode: str

    def summary(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "T_cam_lidar": se3_to_summary(self.T_cam_lidar),
            "camera_intrinsics": {
                "fx": round(self.camera.fx, 4),
                "fy": round(self.camera.fy, 4),
                "cx": round(self.camera.cx, 4),
                "cy": round(self.camera.cy, 4),
                "dist": [round(float(v), 6) for v in self.camera.dist],
            },
            "initial_loss": round(self.initial_loss, 5),
            "final_loss": round(self.final_loss, 5),
            "initial_semantic_acc": None
            if self.initial_semantic_acc is None
            else round(self.initial_semantic_acc, 4),
            "final_semantic_acc": None
            if self.final_semantic_acc is None
            else round(self.final_semantic_acc, 4),
            "initial_edge_dist_px": None
            if self.initial_edge_dist_px is None
            else round(self.initial_edge_dist_px, 3),
            "final_edge_dist_px": None
            if self.final_edge_dist_px is None
            else round(self.final_edge_dist_px, 3),
            "delta_from_init": self.delta_from_init,
        }


# ---------------------------------------------------------------------------
# Feature Extraction Helpers (2D Edge DT, 3D Depth-Discontinuity Edges, Semantic DT)
# ---------------------------------------------------------------------------


def compute_image_edge_dt(
    image: np.ndarray,
    canny_low: int = 60,
    canny_high: int = 160,
    blur_sigma: float = 1.2,
    max_dist: float = 60.0,
) -> np.ndarray:
    """Compute clipped Euclidean distance transform (float32) to Canny edges of an image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    # cv2.distanceTransform computes distance to nearest zero pixel
    inv = np.where(edges > 0, np.uint8(0), np.uint8(255))
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    return np.minimum(dt, float(max_dist)).astype(np.float32)


def extract_lidar_depth_edges(
    points: np.ndarray,
    depth_jump_thresh: float = 0.6,
    min_range: float = 1.5,
    max_range: float = 45.0,
    max_points: int = 6000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract foreground 3D depth-discontinuity edge points and weights.

    Supports both ordered Ouster scans (e.g. 64x2048 = 131072 points) and
    unordered clouds (via spherical azimuth-elevation binning).
    """
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    ranges = np.linalg.norm(pts, axis=1)

    # Fast path for ordered Ouster OS1-64 scans (64 x 2048 or 64 x 1024)
    if pts.shape[0] in (64 * 2048, 64 * 1024):
        n_cols = pts.shape[0] // 64
        r_img = ranges.reshape(64, n_cols)
        valid_r = (r_img > min_range) & (r_img < max_range)

        # Horizontal range jumps along each scan ring (avoids false vertical jumps across flat ground rings)
        r_safe = np.where(valid_r, r_img, 0.0)
        r_left = np.roll(r_safe, 1, axis=1)
        r_right = np.roll(r_safe, -1, axis=1)
        v_left = np.roll(valid_r, 1, axis=1)
        v_right = np.roll(valid_r, -1, axis=1)

        jump_l = np.where(valid_r, np.where(v_left, r_left - r_safe, depth_jump_thresh * 2.0), 0.0)
        jump_r = np.where(valid_r, np.where(v_right, r_right - r_safe, depth_jump_thresh * 2.0), 0.0)

        max_jump = np.maximum(jump_l, jump_r)
        is_edge = valid_r & (max_jump > depth_jump_thresh)

        edge_pts = pts.reshape(64, n_cols, 3)[is_edge]
        edge_w = np.clip(max_jump[is_edge] / (depth_jump_thresh * 4.0), 0.25, 1.0)
    else:
        # Generic unordered cloud: spherical binning (64 elevation x 720 azimuth, Z-up)
        valid_mask = np.isfinite(ranges) & (ranges > min_range) & (ranges < max_range)
        vpts = pts[valid_mask]
        vr = ranges[valid_mask]
        if vpts.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        az = np.arctan2(vpts[:, 1], vpts[:, 0])
        el = np.arcsin(np.clip(vpts[:, 2] / vr, -1.0, 1.0))
        n_el, n_az = 64, 720
        az_bin = np.clip(((az + np.pi) / (2.0 * np.pi) * n_az).astype(np.int32), 0, n_az - 1)
        el_min, el_max = np.percentile(el, [1, 99])
        el_span = max(el_max - el_min, 0.2)
        el_bin = np.clip(((el - el_min) / el_span * (n_el - 1)).astype(np.int32), 0, n_el - 1)

        # Keep minimum range per bin
        grid_r = np.full((n_el, n_az), np.inf, dtype=np.float64)
        grid_idx = np.full((n_el, n_az), -1, dtype=np.int64)
        order = np.argsort(vr)[::-1]  # farthest first so nearest overwrites
        grid_r[el_bin[order], az_bin[order]] = vr[order]
        grid_idx[el_bin[order], az_bin[order]] = order

        valid_g = np.isfinite(grid_r)
        r_safe = np.where(valid_g, grid_r, 0.0)
        r_l = np.roll(r_safe, 1, axis=1)
        r_r = np.roll(r_safe, -1, axis=1)
        v_l = np.roll(valid_g, 1, axis=1)
        v_r = np.roll(valid_g, -1, axis=1)
        jump_l = np.where(valid_g & v_l, r_l - r_safe, 0.0)
        jump_r = np.where(valid_g & v_r, r_r - r_safe, 0.0)
        jump_u = np.zeros_like(r_safe)
        jump_d = np.zeros_like(r_safe)
        jump_u[1:, :] = np.where(valid_g[1:, :] & valid_g[:-1, :], r_safe[:-1, :] - r_safe[1:, :], 0.0)
        jump_d[:-1, :] = np.where(valid_g[:-1, :] & valid_g[1:, :], r_safe[1:, :] - r_safe[:-1, :], 0.0)

        max_jump = np.maximum(np.maximum(jump_l, jump_r), np.maximum(jump_u, jump_d))
        is_edge = valid_g & (max_jump > depth_jump_thresh)
        idxs = grid_idx[is_edge]
        edge_pts = vpts[idxs]
        edge_w = np.clip(max_jump[is_edge] / (depth_jump_thresh * 4.0), 0.25, 1.0)

    if edge_pts.shape[0] > max_points:
        step = max(1, edge_pts.shape[0] // max_points)
        edge_pts = edge_pts[::step][:max_points]
        edge_w = edge_w[::step][:max_points]
    return edge_pts, edge_w


def _bilinear_sample(grid: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Fast bilinear interpolation of a 2D float32 image at fractional pixel coords (N, 2)."""
    h, w = grid.shape
    u = np.clip(uv[:, 0], 0.0, w - 1.001)
    v = np.clip(uv[:, 1], 0.0, h - 1.001)
    u0 = u.astype(np.int32)
    v0 = v.astype(np.int32)
    du = u - u0
    dv = v - v0
    val = (
        (1.0 - du) * (1.0 - dv) * grid[v0, u0]
        + du * (1.0 - dv) * grid[v0, u0 + 1]
        + (1.0 - du) * dv * grid[v0 + 1, u0]
        + du * dv * grid[v0 + 1, u0 + 1]
    )
    return val


@dataclass
class _PreparedFrame:
    edge_pts: np.ndarray
    edge_w: np.ndarray
    edge_dt: Optional[np.ndarray]
    sem_pts: Optional[np.ndarray]
    sem_ids: Optional[np.ndarray]
    sem_weights: Optional[np.ndarray]
    sem_dts: Dict[int, np.ndarray]  # class_id -> distance transform to class mask
    sem_bnd_pts: Optional[np.ndarray]
    sem_bnd_ids: Optional[np.ndarray]
    sem_bnd_w: Optional[np.ndarray]
    sem_bnd_dts: Dict[int, np.ndarray]  # class_id -> distance transform to class boundary
    sky_mask: Optional[np.ndarray]
    img_labels: Optional[np.ndarray]


def _prepare_frame(
    frame: RellisFrame,
    T_init: np.ndarray,
    camera: CameraModel,
    use_edges: bool,
    use_semantics: bool,
    max_sem_pts: int = 8000,
) -> Optional[_PreparedFrame]:
    if frame.os1_points is None or frame.image is None:
        return None

    pts_all = np.asarray(frame.os1_points, dtype=np.float64)[:, :3]
    # Pre-filter to wide forward cone around T_init (within +/-35 deg of FOV) for speed
    p_cam_init = transform_points(T_init, pts_all)
    r = np.linalg.norm(pts_all, axis=1)
    fov_cone = (
        (p_cam_init[:, 2] > 0.5)
        & (r > 1.0)
        & (r < 60.0)
        & (np.abs(p_cam_init[:, 0] / np.maximum(p_cam_init[:, 2], 1e-3)) < 1.2)
        & (np.abs(p_cam_init[:, 1] / np.maximum(p_cam_init[:, 2], 1e-3)) < 0.9)
    )

    edge_pts = np.zeros((0, 3), dtype=np.float64)
    edge_w = np.zeros(0, dtype=np.float64)
    edge_dt = None
    if use_edges:
        ep, ew = extract_lidar_depth_edges(frame.os1_points)
        if ep.shape[0] > 0:
            ep_c = transform_points(T_init, ep)
            m_ep = (
                (ep_c[:, 2] > 0.5)
                & (np.abs(ep_c[:, 0] / np.maximum(ep_c[:, 2], 1e-3)) < 1.1)
                & (np.abs(ep_c[:, 1] / np.maximum(ep_c[:, 2], 1e-3)) < 0.85)
            )
            edge_pts = ep[m_ep]
            edge_w = ew[m_ep]
        edge_dt = compute_image_edge_dt(frame.image)

    sem_pts = sem_ids = sem_weights = None
    sem_bnd_pts = sem_bnd_ids = sem_bnd_w = None
    sem_dts: Dict[int, np.ndarray] = {}
    sem_bnd_dts: Dict[int, np.ndarray] = {}
    sky_mask = None
    img_lbl = frame.image_labels

    if use_semantics and frame.os1_labels is not None and img_lbl is not None:
        if img_lbl.ndim == 3:
            img_lbl = img_lbl[:, :, 0]
        if img_lbl.shape[0] != camera.height or img_lbl.shape[1] != camera.width:
            img_lbl = cv2.resize(
                img_lbl, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST
            )

        lbl3d = frame.os1_labels
        common_classes = sorted(
            (set(np.unique(lbl3d[fov_cone]).tolist()) & set(np.unique(img_lbl).tolist()))
            - {0, 7}
        )
        for cid in common_classes:
            mask_c = img_lbl == cid
            if np.count_nonzero(mask_c) < 25:
                continue
            inv_c = np.where(mask_c, np.uint8(0), np.uint8(255))
            sem_dts[cid] = np.minimum(cv2.distanceTransform(inv_c, cv2.DIST_L2, 5), 120.0).astype(
                np.float32
            )
            # Class silhouette boundary for bidirectional alignment
            kernel = np.ones((3, 3), np.uint8)
            u8_c = mask_c.astype(np.uint8)
            bnd_c = cv2.dilate(u8_c, kernel) - cv2.erode(u8_c, kernel)
            if np.count_nonzero(bnd_c) > 0:
                inv_b = np.where(bnd_c > 0, np.uint8(0), np.uint8(255))
                sem_bnd_dts[cid] = np.minimum(
                    cv2.distanceTransform(inv_b, cv2.DIST_L2, 5), 120.0
                ).astype(np.float32)

        if 7 in np.unique(img_lbl):
            sky_mask = (img_lbl == 7).astype(np.float32)

        # Sample 3D semantic points balanced by class weight
        keep_mask = fov_cone & np.isin(lbl3d, list(sem_dts.keys()))
        idx_all = np.where(keep_mask)[0]
        if idx_all.size > 0:
            # Also detect 3D semantic transition points (both horizontal & vertical ring neighbors)
            if lbl3d.shape[0] in (64 * 2048, 64 * 1024):
                n_cols = lbl3d.shape[0] // 64
                l_grid = lbl3d.reshape(64, n_cols)
                h_bnd = (l_grid != np.roll(l_grid, 1, axis=1)) | (
                    l_grid != np.roll(l_grid, -1, axis=1)
                )
                v_bnd = np.zeros_like(h_bnd)
                v_bnd[1:, :] |= l_grid[1:, :] != l_grid[:-1, :]
                v_bnd[:-1, :] |= l_grid[:-1, :] != l_grid[1:, :]
                bnd3d = (h_bnd | v_bnd).ravel()
                bnd_idx = np.where(keep_mask & bnd3d)[0]
                if bnd_idx.size > max_sem_pts // 2:
                    hi_b = np.isin(lbl3d[bnd_idx], [5, 8, 12, 15, 17, 18, 27])
                    hi_bi = bnd_idx[hi_b]
                    lo_bi = bnd_idx[~hi_b]
                    rem_b = max(400, (max_sem_pts // 2) - hi_bi.size)
                    if lo_bi.size > rem_b:
                        lo_bi = lo_bi[:: max(1, lo_bi.size // rem_b)][:rem_b]
                    bnd_idx = np.concatenate([hi_bi, lo_bi])
                sem_bnd_pts = pts_all[bnd_idx]
                sem_bnd_ids = lbl3d[bnd_idx]
                sem_bnd_w = np.array(
                    [RELLIS_SEMANTIC_WEIGHTS.get(int(c), 1.0) for c in sem_bnd_ids],
                    dtype=np.float64,
                )

            if idx_all.size > max_sem_pts:
                # Preserve all high-weight foreground points (person/pole/fence/barrier/vehicle)
                hi_mask = np.isin(lbl3d[idx_all], [5, 8, 12, 15, 17, 18, 27])
                hi_idx = idx_all[hi_mask]
                lo_idx = idx_all[~hi_mask]
                rem = max(500, max_sem_pts - hi_idx.size)
                if lo_idx.size > rem:
                    lo_idx = lo_idx[:: max(1, lo_idx.size // rem)][:rem]
                idx_all = np.concatenate([hi_idx, lo_idx])

            sem_pts = pts_all[idx_all]
            sem_ids = lbl3d[idx_all]
            sem_weights = np.array(
                [RELLIS_SEMANTIC_WEIGHTS.get(int(c), 1.0) for c in sem_ids], dtype=np.float64
            )

    return _PreparedFrame(
        edge_pts=edge_pts,
        edge_w=edge_w,
        edge_dt=edge_dt,
        sem_pts=sem_pts,
        sem_ids=sem_ids,
        sem_weights=sem_weights,
        sem_dts=sem_dts,
        sem_bnd_pts=sem_bnd_pts,
        sem_bnd_ids=sem_bnd_ids,
        sem_bnd_w=sem_bnd_w,
        sem_bnd_dts=sem_bnd_dts,
        sky_mask=sky_mask,
        img_labels=img_lbl,
    )


def _huber_loss(val: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(val)
    return np.where(a <= delta, 0.5 * a * a / delta, a - 0.5 * delta)


def _evaluate_lidar_cam_objective(
    prepared: Sequence[_PreparedFrame],
    T_cam_lidar: np.ndarray,
    camera: CameraModel,
    edge_weight: float,
    sem_weight: float,
    huber_px: float,
) -> Tuple[float, Optional[float], Optional[float]]:
    """Compute scalar loss, mean semantic accuracy, and mean edge distance (px)."""
    total_edge_cost = 0.0
    total_edge_w = 0.0
    total_edge_px = 0.0

    total_sem_cost = 0.0
    total_sem_w = 0.0
    sem_hits = 0
    sem_tot = 0

    for pf in prepared:
        if edge_weight > 0.0 and pf.edge_dt is not None and pf.edge_pts.shape[0] > 0:
            uv, _, valid = camera.project(pf.edge_pts, T_cam_lidar, margin=2.0)
            if np.count_nonzero(valid) >= 20:
                d_px = _bilinear_sample(pf.edge_dt, uv[valid])
                w = pf.edge_w[valid]
                total_edge_cost += float(np.sum(w * _huber_loss(d_px, huber_px)))
                total_edge_px += float(np.sum(w * d_px))
                total_edge_w += float(np.sum(w))
            else:
                total_edge_cost += 1e4
                total_edge_w += 1.0

        if sem_weight > 0.0 and pf.sem_pts is not None and pf.sem_ids is not None and pf.sem_dts:
            uv, _, valid = camera.project(pf.sem_pts, T_cam_lidar, margin=2.0)
            if np.count_nonzero(valid) >= 20:
                uv_v = uv[valid]
                ids_v = pf.sem_ids[valid]
                w_v = pf.sem_weights[valid]
                # Per-class mask distance (normalized per class so one huge class cannot drown compact objects)
                for cid, dt in pf.sem_dts.items():
                    cm = ids_v == cid
                    if not np.any(cm):
                        continue
                    d_c = _bilinear_sample(dt, uv_v[cm])
                    cw = RELLIS_SEMANTIC_WEIGHTS.get(int(cid), 1.0)
                    total_sem_cost += cw * float(np.mean(_huber_loss(d_c, huber_px)))
                    total_sem_w += cw

                # Semantic accuracy metric
                if pf.img_labels is not None:
                    ui = np.clip(np.round(uv_v[:, 0]).astype(np.int32), 0, camera.width - 1)
                    vi = np.clip(np.round(uv_v[:, 1]).astype(np.int32), 0, camera.height - 1)
                    sem_hits += int(np.count_nonzero(pf.img_labels[vi, ui] == ids_v))
                    sem_tot += int(ids_v.size)

            # Semantic 3D-to-2D silhouette boundary alignment (bidirectional: prevents inward slip)
            if pf.sem_bnd_pts is not None and pf.sem_bnd_ids is not None and pf.sem_bnd_dts:
                uvb, _, valid_b = camera.project(pf.sem_bnd_pts, T_cam_lidar, margin=2.0)
                if np.count_nonzero(valid_b) >= 10:
                    uvb_v = uvb[valid_b]
                    idsb_v = pf.sem_bnd_ids[valid_b]
                    for cid, dtb in pf.sem_bnd_dts.items():
                        cm = idsb_v == cid
                        if not np.any(cm):
                            continue
                        d_b = _bilinear_sample(dtb, uvb_v[cm])
                        cw = RELLIS_SEMANTIC_WEIGHTS.get(int(cid), 1.0) * 0.45
                        total_sem_cost += cw * float(np.mean(_huber_loss(d_b, huber_px)))
                        total_sem_w += cw

    loss = 0.0
    mean_edge = None
    mean_sem_acc = None
    if total_edge_w > 0.0:
        loss += edge_weight * (total_edge_cost / total_edge_w)
        mean_edge = total_edge_px / total_edge_w
    if total_sem_w > 0.0:
        loss += sem_weight * (total_sem_cost / total_sem_w)
    if sem_tot > 0:
        mean_sem_acc = float(sem_hits) / float(sem_tot)
    return loss, mean_sem_acc, mean_edge


def calibrate_lidar_to_camera(
    frames: Sequence[RellisFrame],
    T_init: np.ndarray,
    camera: CameraModel,
    mode: str = "hybrid",
    optimize_translation: bool = True,
    optimize_intrinsics: bool = False,
    rot_prior_deg: float = 6.0,
    trans_prior_m: float = 0.25,
    trans_reg_weight: float = 0.05,
    max_iter_coarse: int = 120,
    max_iter_fine: int = 200,
) -> LidarCameraResult:
    """Recover ``T_cam_lidar`` (and optionally camera intrinsics) without targets.

    Args:
        frames: synchronized ``RellisFrame`` objects with ``os1_points`` and ``image``
            (and optionally ``os1_labels`` + ``image_labels``).
        T_init: initial 4x4 ``T_cam_lidar`` matrix.
        camera: initial ``CameraModel``.
        mode: ``"hybrid"`` (semantic + edge), ``"semantic"``, or ``"edge"`` (label-free).
        optimize_translation: optimize full 6-DOF (True) or rotation-only 3-DOF (False).
        optimize_intrinsics: jointly refine ``(fx, fy, cx, cy, k1, k2)`` in fine stage.
        rot_prior_deg: soft bound / search range for rotation delta in degrees.
        trans_prior_m: soft bound for translation delta in meters.
        trans_reg_weight: gentle quadratic prior on translation change to stabilize
            single-frame depth/scale ambiguity; set to 0.0 with many diverse frames.
    """
    if mode not in ("hybrid", "semantic", "edge"):
        raise ValueError(f"Unsupported mode '{mode}'; choose hybrid, semantic, or edge.")

    use_edges = mode in ("hybrid", "edge")
    use_sem = mode in ("hybrid", "semantic")
    T0 = np.asarray(T_init, dtype=np.float64).copy()
    cam0 = camera.copy()

    prepared: List[_PreparedFrame] = []
    for fr in frames:
        pf = _prepare_frame(fr, T0, cam0, use_edges=use_edges, use_semantics=use_sem)
        if pf is not None:
            prepared.append(pf)
    if not prepared:
        raise RuntimeError("No valid frames with both LiDAR points and images provided.")

    has_sem = any(bool(pf.sem_dts) for pf in prepared)
    eff_sem_w = 1.0 if (use_sem and has_sem) else 0.0
    eff_edge_w = 0.20 if (use_edges and eff_sem_w > 0.0) else (1.0 if use_edges else 0.0)
    eff_mode = (
        "hybrid"
        if (eff_sem_w > 0 and eff_edge_w > 0)
        else ("semantic" if eff_sem_w > 0 else "edge")
    )

    init_loss, init_sem_acc, init_edge_px = _evaluate_lidar_cam_objective(
        prepared, T0, cam0, eff_edge_w, eff_sem_w, huber_px=15.0
    )

    # Stage 1: Coarse rotation search on SO(3) (captures up to +/- rot_prior_deg errors)
    rot_rad_lim = np.radians(rot_prior_deg)

    def _loss_rot(phi_deg: np.ndarray) -> float:
        phi = np.radians(phi_deg)
        if np.max(np.abs(phi)) > rot_rad_lim * 1.5:
            return 1e6 + float(np.sum(phi * phi) * 1e4)
        T_try = perturb_left(T0, np.concatenate([np.zeros(3), phi]))
        val, _, _ = _evaluate_lidar_cam_objective(
            prepared, T_try, cam0, eff_edge_w, eff_sem_w, huber_px=35.0
        )
        return val

    # Grid probe on 1D axes (yaw/pitch/roll) to escape local minima before Powell
    best_phi_deg = np.zeros(3, dtype=np.float64)
    best_val = _loss_rot(best_phi_deg)
    grid_vals = np.linspace(-min(rot_prior_deg, 4.0), min(rot_prior_deg, 4.0), 9)
    for axis in (1, 0, 2):  # pitch/yaw in cam frame first, then roll
        cand_best = best_phi_deg[axis]
        for g in grid_vals:
            trial = best_phi_deg.copy()
            trial[axis] = g
            v = _loss_rot(trial)
            if v < best_val:
                best_val = v
                cand_best = g
        best_phi_deg[axis] = cand_best

    res_rot = minimize(
        _loss_rot,
        best_phi_deg,
        method="Powell",
        options={"maxiter": max_iter_coarse, "xtol": 1e-2, "ftol": 1e-3},
    )
    T_stage1 = perturb_left(T0, np.concatenate([np.zeros(3), np.radians(res_rot.x)]))

    # Stage 2: Fine 6-DOF SE(3) refinement (or 3-DOF rotation refinement)
    if optimize_translation:
        # Scale variables so 1 unit ~ 1 cm translation or 0.5 deg rotation
        def _loss_se3(x: np.ndarray) -> float:
            dt = x[:3] * 0.01  # meters
            dphi = np.radians(x[3:] * 0.5)
            T_try = perturb_left(T_stage1, np.concatenate([dt, dphi]))
            dt_from_0 = T_try[:3, 3] - T0[:3, 3]
            tot_rot_deg = float(se3_error(T_try, T0)["rot_err_deg"])
            if np.linalg.norm(dt_from_0) > trans_prior_m or tot_rot_deg > rot_prior_deg * 1.25:
                return 1e6 + float(np.linalg.norm(dt_from_0) * 1e4 + tot_rot_deg * 1e3)
            val, _, _ = _evaluate_lidar_cam_objective(
                prepared, T_try, cam0, eff_edge_w, eff_sem_w, huber_px=15.0
            )
            reg = trans_reg_weight * max(1.0, init_loss) * float(
                np.sum((dt_from_0 / max(trans_prior_m, 0.05)) ** 2)
            )
            return val + reg

        res_se3 = minimize(
            _loss_se3,
            np.zeros(6, dtype=np.float64),
            method="Powell",
            options={"maxiter": max_iter_fine, "xtol": 5e-3, "ftol": 1e-4},
        )
        T_opt = perturb_left(
            T_stage1, np.concatenate([res_se3.x[:3] * 0.01, np.radians(res_se3.x[3:] * 0.5)])
        )
    else:
        def _loss_rot_fine(phi_deg: np.ndarray) -> float:
            dphi = np.radians(phi_deg)
            T_try = perturb_left(T_stage1, np.concatenate([np.zeros(3), dphi]))
            total_rot = np.linalg.norm(
                np.array(se3_error(T_try, T0)["rot_err_deg"], dtype=np.float64)
            )
            if total_rot > rot_prior_deg * 1.25:
                return 1e6 + float(total_rot * 1e3)
            val, _, _ = _evaluate_lidar_cam_objective(
                prepared, T_try, cam0, eff_edge_w, eff_sem_w, huber_px=15.0
            )
            return val

        res_fine = minimize(
            _loss_rot_fine,
            np.zeros(3, dtype=np.float64),
            method="Powell",
            options={"maxiter": max_iter_fine, "xtol": 5e-3, "ftol": 1e-4},
        )
        T_opt = perturb_left(T_stage1, np.concatenate([np.zeros(3), np.radians(res_fine.x)]))

    cam_opt = cam0.copy()

    # Stage 3 (optional): Joint intrinsic focal/principal-point/distortion refinement
    if optimize_intrinsics:
        def _loss_intr(p: np.ndarray) -> float:
            # p = [dfx_pct, dfy_pct, dcx_px, dcy_px, dk1, dk2]
            if np.any(np.abs(p[:2]) > 0.15) or np.any(np.abs(p[2:4]) > 80.0):
                return 1e6
            c_try = cam0.copy()
            c_try.fx = cam0.fx * (1.0 + p[0])
            c_try.fy = cam0.fy * (1.0 + p[1])
            c_try.cx = cam0.cx + p[2]
            c_try.cy = cam0.cy + p[3]
            c_try.dist[0] = cam0.dist[0] + p[4]
            c_try.dist[1] = cam0.dist[1] + p[5]
            val, _, _ = _evaluate_lidar_cam_objective(
                prepared, T_opt, c_try, eff_edge_w, eff_sem_w, huber_px=15.0
            )
            return val + 0.02 * float(np.sum(p[:2] ** 2) * 100.0 + np.sum(p[4:] ** 2))

        res_i = minimize(
            _loss_intr,
            np.zeros(6, dtype=np.float64),
            method="Powell",
            options={"maxiter": 100, "xtol": 1e-3, "ftol": 1e-4},
        )
        p = res_i.x
        cam_opt.fx = cam0.fx * (1.0 + p[0])
        cam_opt.fy = cam0.fy * (1.0 + p[1])
        cam_opt.cx = cam0.cx + p[2]
        cam_opt.cy = cam0.cy + p[3]
        cam_opt.dist[0] = cam0.dist[0] + p[4]
        cam_opt.dist[1] = cam0.dist[1] + p[5]

    fin_loss, fin_sem_acc, fin_edge_px = _evaluate_lidar_cam_objective(
        prepared, T_opt, cam_opt, eff_edge_w, eff_sem_w, huber_px=15.0
    )

    return LidarCameraResult(
        T_cam_lidar=T_opt,
        camera=cam_opt,
        initial_loss=init_loss,
        final_loss=fin_loss,
        initial_semantic_acc=init_sem_acc,
        final_semantic_acc=fin_sem_acc,
        initial_edge_dist_px=init_edge_px,
        final_edge_dist_px=fin_edge_px,
        delta_from_init=se3_error(T_opt, T0),
        mode=eff_mode,
    )


# ---------------------------------------------------------------------------
# Nerian Stereo 3D-to-LiDAR Registration (Metric 6-DOF via SGBM + ICP)
# ---------------------------------------------------------------------------


def triangulate_stereo_cloud(
    left_img: np.ndarray,
    right_img: np.ndarray,
    stereo: StereoModel,
    min_depth: float = 1.5,
    max_depth: float = 25.0,
    num_disparities: int = 96,
) -> np.ndarray:
    """Rectify stereo pair, compute SGBM disparity, and return 3D points in left camera frame."""
    gl = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY) if left_img.ndim == 3 else left_img
    gr = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY) if right_img.ndim == 3 else right_img
    size = (stereo.left.width, stereo.left.height)

    map1_l, map2_l = cv2.initUndistortRectifyMap(
        stereo.left.K, stereo.left.dist, stereo.R1, stereo.P1, size, cv2.CV_32FC1
    )
    map1_r, map2_r = cv2.initUndistortRectifyMap(
        stereo.right.K, stereo.right.dist, stereo.R2, stereo.P2, size, cv2.CV_32FC1
    )
    rect_l = cv2.remap(gl, map1_l, map2_l, cv2.INTER_LINEAR)
    rect_r = cv2.remap(gr, map1_r, map2_r, cv2.INTER_LINEAR)

    block_size = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=1,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = sgbm.compute(rect_l, rect_r).astype(np.float32) / 16.0
    pts_rect = cv2.reprojectImageTo3D(disp, stereo.Q)
    valid = (disp > 1.5) & np.all(np.isfinite(pts_rect), axis=2)
    z = pts_rect[:, :, 2]
    valid &= (z > min_depth) & (z < max_depth)
    pts_r = pts_rect[valid].astype(np.float64)
    if pts_r.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # Transform from rectified left frame back into unrectified left camera frame
    return pts_r @ stereo.R1  # since p_rect = R1 @ p_left => p_left = R1^T @ p_rect


def calibrate_stereo_to_lidar_3d(
    frames: Sequence[RellisFrame],
    stereo: StereoModel,
    T_os1_left_init: np.ndarray,
    voxel_size: float = 0.25,
) -> Dict[str, object]:
    """Recover ``T_left_os1`` by triangulating Nerian stereo clouds and registering to Ouster via ICP."""
    stereo_clouds, os1_clouds = [], []
    for fr in frames:
        if fr.nerian_left is None or fr.nerian_right is None or fr.os1_points is None:
            continue
        sc = triangulate_stereo_cloud(fr.nerian_left, fr.nerian_right, stereo)
        if sc.shape[0] >= 200:
            stereo_clouds.append(sc)
            os1_clouds.append(fr.os1_points[:, :3])

    if not stereo_clouds:
        raise RuntimeError("No valid stereo+LiDAR frames for 3D stereo-to-LiDAR registration.")

    icp_res = calibrate_lidar_to_lidar(
        source_clouds=stereo_clouds,
        target_clouds=os1_clouds,
        T_init=T_os1_left_init,
        voxel_size=voxel_size,
        min_range=1.5,
        max_range=25.0,
        auto_check_inverse=False,
    )
    return {
        "T_os1_left": icp_res.T_target_source,
        "icp_summary": icp_res.summary(),
    }


# ---------------------------------------------------------------------------
# Visual Overlay Diagnostic
# ---------------------------------------------------------------------------


def render_lidar_projection(
    image: np.ndarray,
    points: np.ndarray,
    T_cam_lidar: np.ndarray,
    camera: CameraModel,
    output_path: Optional[PathLike] = None,
    max_depth: float = 60.0,
    radius: int = 2,
) -> np.ndarray:
    """Project LiDAR points onto image colored by depth (HSV) for visual inspection."""
    uv, depth, valid = camera.project(points, T_cam_lidar)
    out = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    uv_v = uv[valid].astype(np.int32)
    d_v = np.clip(depth[valid], 0.0, max_depth)
    hues = ((d_v / max_depth) * 120.0).astype(np.uint8)
    for (u, v), h in zip(uv_v, hues):
        cv2.circle(out, (int(u), int(v)), radius, (int(h), 255, 255), -1)
    bgr = cv2.cvtColor(out, cv2.COLOR_HSV2BGR)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), bgr)
    return bgr
