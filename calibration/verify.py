"""Independent (orthogonal) multi-sensor calibration verification suite for RELLIS-3D.

Each test validates calibration using an independent physical or geometric signal
different from the optimization objective:
    1. Near- vs. far-range semantic/parallax consistency (isolates translation vs. rotation)
    2. Stereo metric depth (SGBM) vs. projected Ouster depth (tests depth bias & spatial slope)
    3. Independent Ouster vs. Velodyne odometry hand-eye consistency + combined map plane thickness
    4. Stationary accelerometer gravity-vector alignment across all 3 IMUs & Ouster ground normal
       (calibration used gyroscopes only; static gravity is 100% held-out physics)
    5. Straight-line undistortion residual on physical checkerboard edges (tests intrinsics K, D)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import (
    CameraModel,
    StereoModel,
    invert_se3,
    se3_error,
    so3_log,
    transform_points,
)
from .io_rellis import ImuStream, RellisFrame
from .lidar_lidar import calibrate_lidar_to_lidar, voxel_downsample


# ---------------------------------------------------------------------------
# 1. Near- vs. Far-Range Parallax Consistency (Ouster <-> Camera)
# ---------------------------------------------------------------------------


def verify_near_far_parallax(
    frames: Sequence[RellisFrame],
    T_cam_os1: np.ndarray,
    camera: CameraModel,
    depth_bins: Sequence[Tuple[str, float, float]] = (
        ("near_0_8m", 0.5, 8.0),
        ("mid_8_18m", 8.0, 18.0),
        ("far_18_60m", 18.0, 60.0),
    ),
) -> Dict[str, object]:
    """Evaluate 3D->2D semantic accuracy separately across depth buckets (near/mid/far)."""
    fg_classes = {4, 5, 8, 12, 15, 17, 18, 27, 31, 33}
    stats = {name: {"all_h": 0, "all_t": 0, "fg_h": 0, "fg_t": 0} for name, _, _ in depth_bins}

    for fr in frames:
        if fr.os1_points is None or fr.os1_labels is None or fr.image_labels is None:
            continue
        uv, depth, valid = camera.project(fr.os1_points, T_cam_os1, margin=1.0)
        lbl3 = fr.os1_labels
        m = valid & (lbl3 != 0)
        if not np.any(m):
            continue
        uv_m = uv[m]
        d_m = depth[m]
        l3_m = lbl3[m]
        ui = np.clip(np.round(uv_m[:, 0]).astype(np.int32), 0, camera.width - 1)
        vi = np.clip(np.round(uv_m[:, 1]).astype(np.int32), 0, camera.height - 1)
        ok = fr.image_labels[vi, ui] == l3_m
        is_fg = np.isin(l3_m, list(fg_classes))

        for name, d_lo, d_hi in depth_bins:
            bm = (d_m >= d_lo) & (d_m < d_hi)
            if not np.any(bm):
                continue
            s = stats[name]
            s["all_h"] += int(np.count_nonzero(ok & bm))
            s["all_t"] += int(np.count_nonzero(bm))
            s["fg_h"] += int(np.count_nonzero(ok & bm & is_fg))
            s["fg_t"] += int(np.count_nonzero(bm & is_fg))

    out: Dict[str, object] = {}
    for name, _, _ in depth_bins:
        s = stats[name]
        out[name] = {
            "all_acc": round(s["all_h"] / max(s["all_t"], 1), 4),
            "fg_acc": round(s["fg_h"] / max(s["fg_t"], 1), 4) if s["fg_t"] > 0 else None,
            "n_pts": s["all_t"],
            "n_fg_pts": s["fg_t"],
        }
    return out


# ---------------------------------------------------------------------------
# 2. Stereo Metric Depth vs. Projected Ouster Depth (Nerian Stereo <-> Ouster)
# ---------------------------------------------------------------------------


def verify_stereo_vs_lidar_depth(
    frames: Sequence[RellisFrame],
    stereo: StereoModel,
    T_left_os1: np.ndarray,
    min_depth: float = 2.0,
    max_depth: float = 20.0,
    num_disparities: int = 96,
) -> Dict[str, object]:
    """Compare dense SGBM stereo depth against projected Ouster LiDAR depth pixel-by-pixel."""
    size = (stereo.left.width, stereo.left.height)
    m1l, m2l = cv2.initUndistortRectifyMap(
        stereo.left.K, stereo.left.dist, stereo.R1, stereo.P1, size, cv2.CV_32FC1
    )
    m1r, m2r = cv2.initUndistortRectifyMap(
        stereo.right.K, stereo.right.dist, stereo.R2, stereo.P2, size, cv2.CV_32FC1
    )
    bs = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=2,
        numDisparities=num_disparities,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        uniquenessRatio=12,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    diffs, us_all, vs_all, z_os1_all, z_st_all = [], [], [], [], []
    # Rectified left camera model (P1[:3,:3], zero dist) with T_rect_os1 = R1 @ T_left_os1
    T_rect_os1 = np.eye(4, dtype=np.float64)
    T_rect_os1[:3, :3] = stereo.R1 @ T_left_os1[:3, :3]
    T_rect_os1[:3, 3] = stereo.R1 @ T_left_os1[:3, 3]
    cam_rect = CameraModel(
        stereo.P1[0, 0], stereo.P1[1, 1], stereo.P1[0, 2], stereo.P1[1, 2], size[0], size[1]
    )

    for fr in frames:
        if fr.nerian_left is None or fr.nerian_right is None or fr.os1_points is None:
            continue
        gl = cv2.cvtColor(fr.nerian_left, cv2.COLOR_BGR2GRAY) if fr.nerian_left.ndim == 3 else fr.nerian_left
        gr = cv2.cvtColor(fr.nerian_right, cv2.COLOR_BGR2GRAY) if fr.nerian_right.ndim == 3 else fr.nerian_right
        rl = cv2.remap(gl, m1l, m2l, cv2.INTER_LINEAR)
        rr = cv2.remap(gr, m1r, m2r, cv2.INTER_LINEAR)
        disp = sgbm.compute(rl, rr).astype(np.float32) / 16.0
        pts3d = cv2.reprojectImageTo3D(disp, stereo.Q)
        z_map = pts3d[:, :, 2]
        valid_st = (disp > 2.5) & np.isfinite(z_map) & (z_map > min_depth) & (z_map < max_depth)

        uv, z_l, valid_l = cam_rect.project(fr.os1_points, T_rect_os1, min_depth=min_depth, margin=2.0)
        m = valid_l & (z_l < max_depth)
        if not np.any(m):
            continue
        ui = np.round(uv[m, 0]).astype(np.int32)
        vi = np.round(uv[m, 1]).astype(np.int32)
        keep = valid_st[vi, ui]
        if not np.any(keep):
            continue
        z_s = z_map[vi[keep], ui[keep]].astype(np.float64)
        z_o = z_l[m][keep]
        dz = z_s - z_o
        # Reject gross foreground/background occlusion mismatches (> 2.5m)
        inlier = np.abs(dz) < 2.5
        if np.any(inlier):
            diffs.append(dz[inlier])
            us_all.append(ui[keep][inlier].astype(np.float64))
            vs_all.append(vi[keep][inlier].astype(np.float64))
            z_os1_all.append(z_o[inlier])
            z_st_all.append(z_s[inlier])

    if not diffs:
        return {"n_samples": 0}

    dz_all = np.concatenate(diffs)
    u_n = (np.concatenate(us_all) - size[0] * 0.5) / (size[0] * 0.5)  # [-1, +1]
    v_n = (np.concatenate(vs_all) - size[1] * 0.5) / (size[1] * 0.5)
    # Fit linear spatial plane: dz ~ b0 + s_u * u_n + s_v * v_n
    A = np.column_stack([np.ones_like(u_n), u_n, v_n])
    coef, _, _, _ = np.linalg.lstsq(A, dz_all, rcond=None)
    return {
        "n_samples": int(dz_all.size),
        "median_abs_err_m": round(float(np.median(np.abs(dz_all))), 4),
        "mae_m": round(float(np.mean(np.abs(dz_all))), 4),
        "signed_bias_m": round(float(np.median(dz_all)), 4),
        "slope_u_m_per_halfwidth": round(float(coef[1]), 4),
        "slope_v_m_per_halfheight": round(float(coef[2]), 4),
        "within_25cm_pct": round(float(100.0 * np.mean(np.abs(dz_all) < 0.25)), 2),
        "within_50cm_pct": round(float(100.0 * np.mean(np.abs(dz_all) < 0.50)), 2),
    }


# ---------------------------------------------------------------------------
# 3. Independent Ouster vs. Velodyne Odometry Hand-Eye + Combined Plane Thickness
# ---------------------------------------------------------------------------


def verify_lidar_odometry_hand_eye_and_map_thickness(
    frames: Sequence[RellisFrame],
    T_os1_vel_candidates: Dict[str, np.ndarray],
    max_pairs: int = 20,
) -> Dict[str, object]:
    """Verify ``T_os1_vel`` using two independent tests:
    (A) Hand-eye consistency between independent Ouster-only and Velodyne-only ICP odometry.
    (B) Planar surface thickness (smallest PCA eigenvalue sqrt(lambda_0)) on combined clouds.
    """
    valid_frs = [fr for fr in frames if fr.os1_points is not None and fr.vel_points is not None]
    valid_frs = valid_frs[: max_pairs + 1]
    if len(valid_frs) < 4:
        raise RuntimeError("Need >= 4 synchronized Ouster+Velodyne frames.")

    # Compute independent scan-to-scan odometry for Ouster and for Velodyne
    dT_os1_list, dT_vel_list = [], []
    for k in range(len(valid_frs) - 1):
        r_o = calibrate_lidar_to_lidar(
            [valid_frs[k + 1].os1_points],
            [valid_frs[k].os1_points],
            np.eye(4),
            voxel_size=0.25,
            corr_schedule=((2.0, 10), (0.8, 12), (0.35, 12)),
            auto_check_inverse=False,
        )
        r_v = calibrate_lidar_to_lidar(
            [valid_frs[k + 1].vel_points],
            [valid_frs[k].vel_points],
            np.eye(4),
            voxel_size=0.25,
            corr_schedule=((2.0, 10), (0.8, 12), (0.35, 12)),
            auto_check_inverse=False,
        )
        if r_o.inlier_ratio > 0.6 and r_v.inlier_ratio > 0.5:
            dT_os1_list.append(r_o.T_target_source)
            dT_vel_list.append(r_v.T_target_source)

    # Helper to compute median planar thickness sqrt(lambda_0) on ground + near structures
    def _plane_thickness_cm(pts: np.ndarray) -> float:
        ds = voxel_downsample(pts, voxel_size=0.15, min_range=2.0, max_range=25.0)
        if ds.shape[0] < 100:
            return float("nan")
        tree = cKDTree(ds)
        sample = ds[:: max(1, ds.shape[0] // 800)]
        dists, idxs = tree.query(sample, k=16, workers=-1)
        good = dists[:, -1] < 1.2
        if np.count_nonzero(good) < 20:
            return float("nan")
        nbrs = ds[idxs[good]]
        c = nbrs - np.mean(nbrs, axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", c, c) / 16.0
        evals = np.linalg.eigvalsh(cov)
        # Keep planar patches (l1 / l2 > 0.15 and l0 / l2 < 0.08)
        l0 = np.maximum(evals[:, 0], 0.0)
        l1 = np.maximum(evals[:, 1], 1e-12)
        l2 = np.maximum(evals[:, 2], 1e-12)
        planar = (l1 / l2 > 0.15) & (l0 / l2 < 0.12)
        if not np.any(planar):
            return float("nan")
        return float(np.median(np.sqrt(l0[planar])) * 100.0)

    # Baseline Ouster-only surface thickness (averaged over 5 frames)
    sample_frs = valid_frs[:: max(1, len(valid_frs) // 5)][:5]
    os1_only_thick = float(np.nanmean([_plane_thickness_cm(fr.os1_points[:, :3]) for fr in sample_frs]))

    results: Dict[str, object] = {
        "n_odom_pairs": len(dT_os1_list),
        "os1_only_plane_thickness_cm": round(os1_only_thick, 3),
        "candidates": {},
    }

    for name, T_ov in T_os1_vel_candidates.items():
        rot_errs, trans_errs = [], []
        for A, B in zip(dT_os1_list, dT_vel_list):
            # Hand-eye identity: A @ X == X @ B
            lhs = A @ T_ov
            rhs = T_ov @ B
            err = se3_error(lhs, rhs)
            rot_errs.append(float(err["rot_err_deg"]))
            trans_errs.append(float(err["trans_err_m"]))

        comb_thicks = []
        for fr in sample_frs:
            comb = np.vstack([fr.os1_points[:, :3], transform_points(T_ov, fr.vel_points[:, :3])])
            comb_thicks.append(_plane_thickness_cm(comb))
        mean_thick = float(np.nanmean(comb_thicks))

        results["candidates"][name] = {
            "hand_eye_rot_med_deg": round(float(np.median(rot_errs)), 4),
            "hand_eye_rot_mean_deg": round(float(np.mean(rot_errs)), 4),
            "hand_eye_trans_med_cm": round(float(np.median(trans_errs) * 100.0), 3),
            "combined_plane_thickness_cm": round(mean_thick, 3),
            "thickness_increase_cm": round(mean_thick - os1_only_thick, 3),
        }
    return results


# ---------------------------------------------------------------------------
# 4. Stationary Accelerometer Gravity-Vector Check (100% Held-Out from Gyro Calib!)
# ---------------------------------------------------------------------------


def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    u1 = v1 / max(float(np.linalg.norm(v1)), 1e-12)
    u2 = v2 / max(float(np.linalg.norm(v2)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(u1, u2), -1.0, 1.0))))


def verify_static_gravity_alignment(
    imu_os1: ImuStream,
    imu_vn300: ImuStream,
    imu_warthog: ImuStream,
    R_os1imu_vn300: np.ndarray,
    R_os1imu_warthog: np.ndarray,
    R_os1lidar_os1imu: np.ndarray,
    os1_ground_points: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compare static/low-dynamics mean accelerometer gravity vectors across all 3 IMUs
    and against the Ouster LiDAR ground plane normal.

    Note: Multi-IMU calibration used ONLY gyroscopes; accelerometer gravity is
    completely held-out physical ground truth for roll & pitch!
    """
    # Select low-excitation samples (|gyro - median| < 0.04 rad/s and |a| within 1.0 m/s^2 of g)
    def _mean_gravity_vec(imu: ImuStream) -> Tuple[np.ndarray, int]:
        g_mag = np.linalg.norm(imu.accel, axis=1)
        w_dev = np.linalg.norm(imu.gyro - np.median(imu.gyro, axis=0), axis=1)
        quiet = (w_dev < 0.04) & (np.abs(g_mag - np.median(g_mag)) < 0.5)
        if np.count_nonzero(quiet) < 20:
            quiet = np.ones(imu.timestamps.size, dtype=bool)
        g_vec = np.mean(imu.accel[quiet], axis=0)
        return g_vec, int(np.count_nonzero(quiet))

    g_o1, n_o1 = _mean_gravity_vec(imu_os1)
    g_vn, n_vn = _mean_gravity_vec(imu_vn300)
    g_wh, n_wh = _mean_gravity_vec(imu_warthog)

    # Note: VectorNav VN-300 measures specific force (upward reaction ~ -g in NED = -9.81 along +z_down,
    # i.e. same physical specific-force vector f = a - g as Ouster/Warthog when rotated properly!)
    # Check both direct angle and sign-aware angle (some IMU drivers negate accel convention)
    g_vn_in_o1 = R_os1imu_vn300 @ g_vn
    g_wh_in_o1 = R_os1imu_warthog @ g_wh

    ang_vn_raw = _angle_deg(g_o1, g_vn)
    ang_vn_cal = _angle_deg(g_o1, g_vn_in_o1)
    ang_wh_raw = _angle_deg(g_o1, g_wh)
    ang_wh_cal = _angle_deg(g_o1, g_wh_in_o1)

    res: Dict[str, object] = {
        "samples_used": {"os1_imu": n_o1, "vn300": n_vn, "warthog": n_wh},
        "accel_norm_mps2": {
            "os1_imu": round(float(np.linalg.norm(g_o1)), 3),
            "vn300": round(float(np.linalg.norm(g_vn)), 3),
            "warthog": round(float(np.linalg.norm(g_wh)), 3),
        },
        "os1_vs_vn300_gravity_deg": {
            "before_raw": round(ang_vn_raw, 3),
            "after_calibrated": round(ang_vn_cal, 3),
        },
        "os1_vs_warthog_gravity_deg": {
            "before_raw": round(ang_wh_raw, 3),
            "after_calibrated": round(ang_wh_cal, 3),
        },
    }

    if os1_ground_points is not None:
        pts = os1_ground_points[:, :3]
        # Fit dominant ground plane in near field (3..15m, z < -0.5m)
        m = (pts[:, 2] < -0.5) & (pts[:, 2] > -2.0) & (np.hypot(pts[:, 0], pts[:, 1]) > 3.0) & (np.hypot(pts[:, 0], pts[:, 1]) < 15.0)
        gp = pts[m]
        if gp.shape[0] > 200:
            c = gp - np.mean(gp, axis=0)
            _, _, Vt = np.linalg.svd(c, full_matrices=False)
            n_gnd = Vt[2]
            if n_gnd[2] < 0:
                n_gnd = -n_gnd
            g_in_lidar = R_os1lidar_os1imu @ g_o1
            if g_in_lidar[2] < 0:
                g_in_lidar = -g_in_lidar
            res["gravity_vs_os1_ground_normal_deg"] = round(_angle_deg(g_in_lidar, n_gnd), 3)
    return res


# ---------------------------------------------------------------------------
# 5. Straight-Line Undistortion Check (Camera Intrinsics K, D)
# ---------------------------------------------------------------------------


def verify_straight_line_undistortion(
    image_paths: Sequence[str],
    camera: CameraModel,
    pattern_size: Tuple[int, int] = (9, 6),
    max_images: int = 25,
) -> Dict[str, object]:
    """Measure RMS collinearity error (px) along checkerboard rows/cols before vs. after undistortion."""
    cols, rows = pattern_size
    raw_errs, undist_errs = [], []
    used = 0

    for p in image_paths[:max_images]:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ok, corners = cv2.findChessboardCornersSB(
            norm, pattern_size, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        )
        if not ok or corners is None:
            continue
        pts_raw = corners.reshape(rows, cols, 2).astype(np.float64)
        pts_und = cv2.undistortPoints(corners, camera.K, camera.dist, P=camera.K).reshape(
            rows, cols, 2
        ).astype(np.float64)

        def _line_rms(grid: np.ndarray) -> List[float]:
            errs = []
            # Check every row (length=cols) and every column (length=rows)
            for line in [grid[r, :, :] for r in range(rows)] + [grid[:, c, :] for c in range(cols)]:
                mu = np.mean(line, axis=0)
                _, _, Vt = np.linalg.svd(line - mu, full_matrices=False)
                n_perp = Vt[1]
                d = (line - mu) @ n_perp
                errs.append(float(np.sqrt(np.mean(d * d))))
            return errs

        raw_errs.extend(_line_rms(pts_raw))
        undist_errs.extend(_line_rms(pts_und))
        used += 1

    if used == 0:
        return {"used_images": 0}
    return {
        "used_images": used,
        "raw_collinearity_rms_px": round(float(np.mean(raw_errs)), 4),
        "undistorted_collinearity_rms_px": round(float(np.mean(undist_errs)), 4),
        "max_undistorted_line_rms_px": round(float(np.max(undist_errs)), 4),
        "straightness_improvement_x": round(float(np.mean(raw_errs) / max(np.mean(undist_errs), 1e-6)), 2),
    }
