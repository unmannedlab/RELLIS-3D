"""Target-board LiDAR-to-Camera 6-DOF calibration for RELLIS-3D stationary calibration bags.

Designed for ``calibration/raw_data/extrinsic_calib_data_config_launch`` (a stationary
robot observing a handheld planar calibration board across diverse positions & depths):
    1. Computes static background range image across the bag to isolate foreground
       dynamic points (person + calibration board) with zero ground/foliage clutter.
    2. Fits a RANSAC plane + 2D in-plane extent filter to extract exact 3D board
       interior and perimeter points.
    3. Segments the bright rectangular board silhouette in 2D camera images (filling
       AprilTag/checkerboard interior patterns) and computes mask + perimeter DTs.
    4. Jointly optimizes 6-DOF ``T_cam_lidar`` across all synchronized board views so
       3D board interiors stay inside the 2D mask and 3D board perimeters snap onto
       the 2D board edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize

from .geometry import CameraModel, perturb_left, se3_error, se3_to_summary
from .io_rellis import RellisFrame
from .lidar_camera import _bilinear_sample, _huber_loss


@dataclass
class TargetBoardResult:
    T_cam_lidar: np.ndarray
    camera: CameraModel
    num_frames_used: int
    initial_perimeter_err_px: float
    final_perimeter_err_px: float
    initial_inside_ratio: float
    final_inside_ratio: float
    delta_from_init: Dict[str, object]

    def summary(self) -> Dict[str, object]:
        return {
            "T_cam_lidar": se3_to_summary(self.T_cam_lidar),
            "num_frames_used": self.num_frames_used,
            "initial_perimeter_err_px": round(self.initial_perimeter_err_px, 3),
            "final_perimeter_err_px": round(self.final_perimeter_err_px, 3),
            "initial_inside_ratio": round(self.initial_inside_ratio, 4),
            "final_inside_ratio": round(self.final_inside_ratio, 4),
            "delta_from_init": self.delta_from_init,
        }


def _compute_background_ranges(frames: Sequence[RellisFrame]) -> Optional[np.ndarray]:
    """Compute per-beam static background range (85th percentile) for ordered Ouster scans."""
    r_stack = []
    n_expected = None
    for fr in frames:
        if fr.os1_points is None:
            continue
        if n_expected is None:
            n_expected = fr.os1_points.shape[0]
        if fr.os1_points.shape[0] != n_expected:
            continue
        r = np.linalg.norm(fr.os1_points[:, :3], axis=1)
        r = np.where(r > 0.5, r, 100.0)
        r_stack.append(r.astype(np.float32))
    if len(r_stack) < 5:
        return None
    return np.percentile(np.stack(r_stack, axis=0), 85, axis=0)


def _extract_3d_board_points(
    points: np.ndarray,
    bg_ranges: Optional[np.ndarray],
    T_cam_lidar_init: np.ndarray,
    camera: CameraModel,
    min_range: float = 1.2,
    max_range: float = 8.5,
    plane_thresh: float = 0.025,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract 3D board (interior_pts, perimeter_pts) from an Ouster scan via bg-sub + RANSAC."""
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    r = np.linalg.norm(pts, axis=1)
    # Keep foreground points roughly in front of the camera
    uv, depth, _ = camera.project(pts, T_cam_lidar_init, min_depth=min_range)
    in_wide_fov = (
        (depth > min_range)
        & (depth < max_range)
        & np.isfinite(uv[:, 0])
        & (uv[:, 0] > -camera.width * 0.25)
        & (uv[:, 0] < camera.width * 1.25)
        & (uv[:, 1] > -camera.height * 0.25)
        & (uv[:, 1] < camera.height * 1.25)
    )
    if bg_ranges is not None and bg_ranges.size == pts.shape[0]:
        fg_mask = in_wide_fov & ((bg_ranges - r) > 0.45)
    else:
        fg_mask = in_wide_fov

    fg_pts = pts[fg_mask]
    if fg_pts.shape[0] < 120:
        return None

    # RANSAC for dominant near-vertical board plane (rejects ground & person's legs/body)
    rng = np.random.default_rng(0)
    best_inliers = np.zeros(fg_pts.shape[0], dtype=bool)
    best_count = 0
    best_n = np.array([1.0, 0.0, 0.0])
    best_d = 0.0
    n_pts = fg_pts.shape[0]

    for _ in range(180):
        tri = fg_pts[rng.choice(n_pts, 3, replace=False)]
        n_vec = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-4:
            continue
        n_vec /= norm
        # Board is held roughly vertical (normal nearly horizontal, |n_z| < 0.65)
        if abs(n_vec[2]) > 0.65:
            continue
        d_val = -float(np.dot(n_vec, tri[0]))
        dists = np.abs(fg_pts @ n_vec + d_val)
        inl = dists < plane_thresh
        cnt = int(np.count_nonzero(inl))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
            best_n = n_vec
            best_d = d_val

    if best_count < 100:
        return None

    plane_pts = fg_pts[best_inliers]
    # Keep dense main cluster around median point (drops stray limbs / tripod legs on same plane)
    med = np.median(plane_pts, axis=0)
    close = np.linalg.norm(plane_pts - med, axis=1) < 1.05
    board_pts = plane_pts[close]
    if board_pts.shape[0] < 80:
        return None

    # Re-fit plane via PCA and project to 2D board coordinates to find perimeter points
    center = np.mean(board_pts, axis=0)
    centered = board_pts - center
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    # Vt[0], Vt[1] span board plane; Vt[2] is board normal
    u_coord = centered @ Vt[0]
    v_coord = centered @ Vt[1]
    u_span = float(np.percentile(u_coord, 98) - np.percentile(u_coord, 2))
    v_span = float(np.percentile(v_coord, 98) - np.percentile(v_coord, 2))
    # Verify physical board size (~0.6m to 1.6m on each side)
    if not (0.55 <= u_span <= 1.75 and 0.45 <= v_span <= 1.75):
        return None

    # Perimeter points: outer extremes along fine bins of u and v
    perim_indices = set()
    n_bins = 28
    u_min, u_max = float(u_coord.min()), float(u_coord.max())
    v_min, v_max = float(v_coord.min()), float(v_coord.max())
    for b in range(n_bins):
        lo = u_min + (u_max - u_min) * b / n_bins
        hi = u_min + (u_max - u_min) * (b + 1) / n_bins
        idx_b = np.where((u_coord >= lo) & (u_coord <= hi))[0]
        if idx_b.size >= 2:
            perim_indices.add(int(idx_b[np.argmin(v_coord[idx_b])]))
            perim_indices.add(int(idx_b[np.argmax(v_coord[idx_b])]))
        lo_v = v_min + (v_max - v_min) * b / n_bins
        hi_v = v_min + (v_max - v_min) * (b + 1) / n_bins
        idx_v = np.where((v_coord >= lo_v) & (v_coord <= hi_v))[0]
        if idx_v.size >= 2:
            perim_indices.add(int(idx_v[np.argmin(u_coord[idx_v])]))
            perim_indices.add(int(idx_v[np.argmax(u_coord[idx_v])]))

    if len(perim_indices) < 20:
        return None

    perim_pts = board_pts[sorted(perim_indices)]
    # Subsample interior points for fast evaluation
    if board_pts.shape[0] > 400:
        board_pts = board_pts[:: max(1, board_pts.shape[0] // 400)]
    return board_pts, perim_pts


def _segment_2d_white_board(
    image: np.ndarray,
    expected_uv_center: Tuple[float, float],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Segment the handheld white calibration board -> (mask_bool, dt_inside, dt_perimeter)."""
    h, w = image.shape[:2]
    if image.ndim == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # White board: very high value (V > 215) and very low saturation (S < 35)
        white = (hsv[:, :, 2] > 210) & (hsv[:, :, 1] < 40)
    else:
        white = image > 210

    # Morphological cleanup to separate board from thin sky glare touches
    u8 = (white.astype(np.uint8)) * 255
    # Ignore pure sky top strip only if merged: instead check contours near expected_uv_center
    # First close small internal tag gaps, then find contours
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k_open)

    # Also detect dark-tag-enclosed white board using flood-free external contours on dilated white
    # Wait: if the white board touches bright sky at the top, HSV V>210 might merge board with sky!
    # Distinguish sky (cyan/blue tint: B > R+15 or S > 18) from neutral white board (|B-R| < 18, V > 235)!
    if image.ndim == 3:
        b = image[:, :, 0].astype(np.int16)
        g = image[:, :, 1].astype(np.int16)
        r = image[:, :, 2].astype(np.int16)
        # Sky in RELLIS-3D is noticeably cyan/blue (b - r > 15 or g - r > 10), whereas the white foamboard is neutral white!
        neutral_white = (r > 210) & (g > 210) & (b > 210) & (np.abs(b - r) < 22) & (np.abs(g - r) < 18)
        u8 = (neutral_white.astype(np.uint8)) * 255
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    cx_exp, cy_exp = expected_uv_center
    best_cnt = None
    best_score = -1.0
    img_area = float(w * h)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.015 * img_area or area > 0.65 * img_area:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 1.0:
            continue
        # Reject huge irregular sky blobs that span full image top width
        x, y, bw, bh = cv2.boundingRect(hull)
        if y <= 2 and bw > 0.85 * w:
            continue
        # Board hull is roughly quadrilateral/rectangular (aspect ratio 0.45..2.2, high rect fill)
        rect = cv2.minAreaRect(hull)
        rw, rh = rect[1]
        if min(rw, rh) < 20:
            continue
        rect_fill = hull_area / max(rw * rh, 1.0)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if rect_fill < 0.72 or aspect > 2.2:
            continue
        # Check proximity to expected projected 3D board center
        M = cv2.moments(hull)
        if M["m00"] < 1.0:
            continue
        mx, my = M["m10"] / M["m00"], M["m01"] / M["m00"]
        dist = float(np.hypot(mx - cx_exp, my - cy_exp))
        if dist > 0.35 * max(w, h):
            continue
        score = rect_fill * area / (1.0 + dist / 100.0)
        if score > best_score:
            best_score = score
            best_cnt = hull

    if best_cnt is None:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [best_cnt], -1, 255, thickness=cv2.FILLED)
    perim = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(perim, [best_cnt], -1, 255, thickness=2)

    dt_in = np.minimum(cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5), 150.0).astype(np.float32)
    dt_perim = np.minimum(cv2.distanceTransform(255 - perim, cv2.DIST_L2, 5), 150.0).astype(np.float32)
    return mask > 0, dt_in, dt_perim


def calibrate_lidar_to_camera_board(
    frames: Sequence[RellisFrame],
    T_init: np.ndarray,
    camera: CameraModel,
    image_attr: str = "image",
    rot_prior_deg: float = 5.0,
    trans_prior_m: float = 0.25,
) -> TargetBoardResult:
    """Calibrate 6-DOF ``T_cam_lidar`` using planar handheld calibration board frames."""
    bg_ranges = _compute_background_ranges(frames)
    T0 = np.asarray(T_init, dtype=np.float64).copy()

    pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fr in frames:
        img = getattr(fr, image_attr, None)
        if img is None or fr.os1_points is None:
            continue
        res3d = _extract_3d_board_points(fr.os1_points, bg_ranges, T0, camera)
        if res3d is None:
            continue
        interior_3d, perim_3d = res3d
        uv_c, _, _ = camera.project(np.mean(interior_3d, axis=0, keepdims=True), T0)
        if not np.all(np.isfinite(uv_c)):
            continue
        res2d = _segment_2d_white_board(img, (float(uv_c[0, 0]), float(uv_c[0, 1])))
        if res2d is None:
            continue
        mask2d, dt_in, dt_perim = res2d
        pairs.append((interior_3d, perim_3d, mask2d, dt_in, dt_perim))

    if len(pairs) < 3:
        raise RuntimeError(f"Only {len(pairs)} clean board frames found (need >= 3).")

    def _eval(T: np.ndarray, huber_px: float = 15.0) -> Tuple[float, float, float]:
        perim_errs = []
        in_errs = []
        in_hits = 0
        in_tot = 0
        for pts_in, pts_perim, mask2d, dt_in, dt_perim in pairs:
            uv_p, _, vp = camera.project(pts_perim, T, margin=1.0)
            if np.count_nonzero(vp) < 10:
                return 1e5, 1e3, 0.0
            dp = _bilinear_sample(dt_perim, uv_p[vp])
            perim_errs.append(dp)

            uv_i, _, vi = camera.project(pts_in, T, margin=1.0)
            if np.count_nonzero(vi) < 20:
                return 1e5, 1e3, 0.0
            di = _bilinear_sample(dt_in, uv_i[vi])
            in_errs.append(di)

            ui = np.clip(np.round(uv_i[vi, 0]).astype(np.int32), 0, camera.width - 1)
            vi_px = np.clip(np.round(uv_i[vi, 1]).astype(np.int32), 0, camera.height - 1)
            in_hits += int(np.count_nonzero(mask2d[vi_px, ui]))
            in_tot += int(vi_px.size)

        all_p = np.concatenate(perim_errs)
        all_i = np.concatenate(in_errs)
        loss = float(np.mean(_huber_loss(all_p, huber_px))) + 1.5 * float(
            np.mean(_huber_loss(all_i, huber_px))
        )
        return loss, float(np.median(all_p)), float(in_hits) / float(max(in_tot, 1))

    _, init_perim_px, init_in_ratio = _eval(T0)

    # Stage 1: Coarse rotation alignment
    def _loss_rot(phi_deg: np.ndarray) -> float:
        if np.max(np.abs(phi_deg)) > rot_prior_deg * 1.5:
            return 1e6 + float(np.sum(phi_deg * phi_deg) * 1e3)
        T = perturb_left(T0, np.concatenate([np.zeros(3), np.radians(phi_deg)]))
        return _eval(T, huber_px=30.0)[0]

    res1 = minimize(_loss_rot, np.zeros(3), method="Powell", options={"maxiter": 150, "xtol": 1e-2})
    T_s1 = perturb_left(T0, np.concatenate([np.zeros(3), np.radians(res1.x)]))

    # Stage 2: Full 6-DOF refinement
    def _loss_se3(x: np.ndarray) -> float:
        dt = x[:3] * 0.01
        dphi = np.radians(x[3:] * 0.5)
        T = perturb_left(T_s1, np.concatenate([dt, dphi]))
        err = se3_error(T, T0)
        if float(err["rot_err_deg"]) > rot_prior_deg * 1.5 or float(err["trans_err_m"]) > trans_prior_m * 1.5:
            return 1e6 + float(err["rot_err_deg"] ** 2 + err["trans_err_m"] ** 2 * 100.0)
        return _eval(T, huber_px=10.0)[0]

    res2 = minimize(_loss_se3, np.zeros(6), method="Powell", options={"maxiter": 300, "xtol": 2e-3})
    T_opt = perturb_left(T_s1, np.concatenate([res2.x[:3] * 0.01, np.radians(res2.x[3:] * 0.5)]))
    _, fin_perim_px, fin_in_ratio = _eval(T_opt)

    return TargetBoardResult(
        T_cam_lidar=T_opt,
        camera=camera,
        num_frames_used=len(pairs),
        initial_perimeter_err_px=init_perim_px,
        final_perimeter_err_px=fin_perim_px,
        initial_inside_ratio=init_in_ratio,
        final_inside_ratio=fin_in_ratio,
        delta_from_init=se3_error(T_opt, T0),
    )
