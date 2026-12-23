"""Camera intrinsic, distortion, and stereo extrinsic recovery (target-based & targetless).

Covers:
    * Target-based monocular checkerboard calibration (Basler RGB / Nerian Left / Right)
    * Target-based stereo calibration & rectification (Nerian Karmin2 -> nerian_camera_info.yaml)
    * Targetless stereo extrinsic refinement via epipolar Sampson-error minimization
      on SO(3) x S^2 (recovers stereo rotation/direction drift without a checkerboard)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import (
    CameraModel,
    StereoModel,
    project_to_so3,
    se3_error,
    se3_to_summary,
    skew,
    so3_exp,
)


PathLike = Union[str, Path]


@dataclass
class MonoCalibResult:
    camera: CameraModel
    rms_reproj_px: float
    used_images: int
    rejected_images: int
    per_image_errors_px: List[float]

    def summary(self) -> Dict[str, object]:
        return {
            "fx": round(self.camera.fx, 4),
            "fy": round(self.camera.fy, 4),
            "cx": round(self.camera.cx, 4),
            "cy": round(self.camera.cy, 4),
            "dist": [round(float(v), 6) for v in self.camera.dist],
            "size": [self.camera.width, self.camera.height],
            "rms_reproj_px": round(self.rms_reproj_px, 4),
            "used_images": self.used_images,
            "rejected_images": self.rejected_images,
        }


@dataclass
class StereoTargetlessResult:
    stereo: StereoModel
    initial_epipolar_err_px: float
    final_epipolar_err_px: float
    initial_vert_disparity_px: float
    final_vert_disparity_px: float
    num_inliers: int
    delta_from_init: Dict[str, object]

    def summary(self) -> Dict[str, object]:
        return {
            "T_right_left": se3_to_summary(self.stereo.T_right_left),
            "baseline_m": round(self.stereo.baseline_m, 6),
            "initial_epipolar_err_px": round(self.initial_epipolar_err_px, 4),
            "final_epipolar_err_px": round(self.final_epipolar_err_px, 4),
            "initial_vert_disparity_px": round(self.initial_vert_disparity_px, 4),
            "final_vert_disparity_px": round(self.final_vert_disparity_px, 4),
            "num_inliers": self.num_inliers,
            "delta_from_init": self.delta_from_init,
        }


# ---------------------------------------------------------------------------
# Target-based Checkerboard Calibration (Calibration Raw Data)
# ---------------------------------------------------------------------------


def _detect_checkerboard(
    gray: np.ndarray,
    pattern_size: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Detect inner checkerboard corners with contrast normalization & subpixel refinement."""
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sb_flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(norm, pattern_size, sb_flags)
    if ok and corners is not None:
        return corners.astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(norm, pattern_size, flags)
    if not ok or corners is None:
        return None
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    corners = cv2.cornerSubPix(norm, corners, (11, 11), (-1, -1), term)
    return corners


def _make_board_object_points(pattern_size: Tuple[int, int], square_size_m: float) -> np.ndarray:
    cols, rows = pattern_size
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    return obj


def _load_images(images: Sequence[Union[PathLike, np.ndarray]]) -> List[np.ndarray]:
    out = []
    for item in images:
        if isinstance(item, np.ndarray):
            out.append(item)
        else:
            img = cv2.imread(str(item), cv2.IMREAD_UNCHANGED)
            if img is not None:
                out.append(img)
    return out


def calibrate_mono_checkerboard(
    images: Sequence[Union[PathLike, np.ndarray]],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.10,
    outlier_thresh_px: float = 1.5,
) -> MonoCalibResult:
    """Calibrate monocular camera intrinsics & 5-parameter distortion from checkerboard images."""
    imgs = _load_images(images)
    if not imgs:
        raise ValueError("No valid calibration images provided.")

    objp = _make_board_object_points(pattern_size, square_size_m)
    obj_pts, img_pts = [], []
    h, w = imgs[0].shape[:2]

    for img in imgs:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners = _detect_checkerboard(gray, pattern_size)
        if corners is not None:
            obj_pts.append(objp)
            img_pts.append(corners)

    if len(obj_pts) < 3:
        raise RuntimeError(
            f"Checkerboard {pattern_size} detected in only {len(obj_pts)} images (need >= 3)."
        )

    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None)

    def _per_img_errs(op, ip, K_, D_, rv, tv) -> List[float]:
        errs = []
        for o, p, r, t in zip(op, ip, rv, tv):
            proj, _ = cv2.projectPoints(o, r, t, K_, D_)
            e = float(np.sqrt(np.mean(np.sum((p - proj) ** 2, axis=2))))
            errs.append(e)
        return errs

    errs = _per_img_errs(obj_pts, img_pts, K, D, rvecs, tvecs)
    keep = [i for i, e in enumerate(errs) if e <= outlier_thresh_px]
    rejected = len(obj_pts) - len(keep)

    if len(keep) >= 3 and rejected > 0:
        obj_pts = [obj_pts[i] for i in keep]
        img_pts = [img_pts[i] for i in keep]
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None)
        errs = _per_img_errs(obj_pts, img_pts, K, D, rvecs, tvecs)

    cam = CameraModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2], width=w, height=h, dist=D.ravel())
    return MonoCalibResult(
        camera=cam,
        rms_reproj_px=float(rms),
        used_images=len(obj_pts),
        rejected_images=rejected,
        per_image_errors_px=errs,
    )


def calibrate_stereo_checkerboard(
    left_images: Sequence[Union[PathLike, np.ndarray]],
    right_images: Sequence[Union[PathLike, np.ndarray]],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.10,
    fix_intrinsics: bool = False,
    init_left: Optional[CameraModel] = None,
    init_right: Optional[CameraModel] = None,
) -> StereoModel:
    """Calibrate Nerian stereo intrinsics + extrinsics + rectification from checkerboard pairs."""
    l_imgs = _load_images(left_images)
    r_imgs = _load_images(right_images)
    if len(l_imgs) != len(r_imgs) or len(l_imgs) < 3:
        raise ValueError("Need >= 3 synchronized left/right checkerboard image pairs.")

    h, w = l_imgs[0].shape[:2]
    objp = _make_board_object_points(pattern_size, square_size_m)
    obj_pts, l_pts, r_pts = [], [], []
    for li, ri in zip(l_imgs, r_imgs):
        gl = cv2.cvtColor(li, cv2.COLOR_BGR2GRAY) if li.ndim == 3 else li
        gr = cv2.cvtColor(ri, cv2.COLOR_BGR2GRAY) if ri.ndim == 3 else ri
        cl = _detect_checkerboard(gl, pattern_size)
        cr = _detect_checkerboard(gr, pattern_size)
        if cl is not None and cr is not None:
            obj_pts.append(objp)
            l_pts.append(cl)
            r_pts.append(cr)

    if len(obj_pts) < 3:
        raise RuntimeError(f"Detected stereo checkerboard in only {len(obj_pts)} pairs (need >= 3).")

    if init_left is not None and init_right is not None:
        K1, D1 = init_left.K.copy(), init_left.dist.reshape(1, 5).copy()
        K2, D2 = init_right.K.copy(), init_right.dist.reshape(1, 5).copy()
    else:
        _, K1, D1, _, _ = cv2.calibrateCamera(obj_pts, l_pts, (w, h), None, None)
        _, K2, D2, _, _ = cv2.calibrateCamera(obj_pts, r_pts, (w, h), None, None)

    flags = cv2.CALIB_FIX_INTRINSIC if fix_intrinsics else cv2.CALIB_USE_INTRINSIC_GUESS
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj_pts, l_pts, r_pts, K1, D1, K2, D2, (w, h), criteria=term, flags=flags
    )

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, (w, h), R, np.asarray(T, dtype=np.float64).reshape(3, 1), alpha=0
    )
    left_cam = CameraModel(K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2], w, h, D1.ravel())
    right_cam = CameraModel(K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2], w, h, D2.ravel())
    return StereoModel(
        left=left_cam,
        right=right_cam,
        R=R,
        T=T.ravel(),
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        reprojection_error=float(rms),
    )


# ---------------------------------------------------------------------------
# Targetless Stereo Extrinsic Refinement (Epipolar Sampson Error on SO(3) x S^2)
# ---------------------------------------------------------------------------


def extract_stereo_correspondences(
    left_images: Sequence[np.ndarray],
    right_images: Sequence[np.ndarray],
    left_cam: CameraModel,
    right_cam: CameraModel,
    max_per_pair: int = 400,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract RANSAC-filtered normalized correspondences (x1_n, x2_n) across stereo pairs."""
    if hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=1500)
        norm_type = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=2000)
        norm_type = cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type)

    all_p1, all_p2 = [], []
    for li, ri in zip(left_images, right_images):
        gl = cv2.cvtColor(li, cv2.COLOR_BGR2GRAY) if li.ndim == 3 else li
        gr = cv2.cvtColor(ri, cv2.COLOR_BGR2GRAY) if ri.ndim == 3 else ri
        kp1, des1 = det.detectAndCompute(gl, None)
        kp2, des2 = det.detectAndCompute(gr, None)
        if des1 is None or des2 is None or len(kp1) < 16 or len(kp2) < 16:
            continue
        matches = matcher.knnMatch(des1, des2, k=2)
        good = []
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 12:
            continue
        good = sorted(good, key=lambda m: m.distance)[: max_per_pair * 2]
        pts1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 1, 2)
        pts2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 1, 2)

        # Undistort to normalized camera rays
        n1 = cv2.undistortPoints(pts1, left_cam.K, left_cam.dist).reshape(-1, 2)
        n2 = cv2.undistortPoints(pts2, right_cam.K, right_cam.dist).reshape(-1, 2)
        _, mask = cv2.findEssentialMat(
            n1, n2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.005
        )
        if mask is None:
            continue
        inl = mask.ravel().astype(bool)
        if np.count_nonzero(inl) >= 10:
            all_p1.append(n1[inl][:max_per_pair])
            all_p2.append(n2[inl][:max_per_pair])

    if not all_p1:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.vstack(all_p1), np.vstack(all_p2)


def _sampson_residuals_px(
    n1: np.ndarray,
    n2: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    focal_px: float,
) -> np.ndarray:
    """Compute signed Sampson epipolar residuals scaled to approximate pixels."""
    t_unit = t / max(float(np.linalg.norm(t)), 1e-12)
    E = skew(t_unit) @ R
    x1 = np.column_stack([n1, np.ones(n1.shape[0])])
    x2 = np.column_stack([n2, np.ones(n2.shape[0])])
    Ex1 = (E @ x1.T).T
    Etx2 = (E.T @ x2.T).T
    num = np.sum(x2 * Ex1, axis=1)
    denom = np.sqrt(
        Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2 + 1e-12
    )
    return (num / denom) * focal_px


def _vertical_rectified_disparity_px(
    n1: np.ndarray,
    n2: np.ndarray,
    stereo: StereoModel,
) -> float:
    """Compute mean absolute vertical disparity (pixels) in rectified coordinates."""
    x1 = np.column_stack([n1, np.ones(n1.shape[0])])
    x2 = np.column_stack([n2, np.ones(n2.shape[0])])
    r1 = (stereo.R1 @ x1.T).T
    r2 = (stereo.R2 @ x2.T).T
    v1 = stereo.P1[1, 1] * (r1[:, 1] / r1[:, 2]) + stereo.P1[1, 2]
    v2 = stereo.P2[1, 1] * (r2[:, 1] / r2[:, 2]) + stereo.P2[1, 2]
    return float(np.median(np.abs(v1 - v2)))


def refine_stereo_targetless(
    stereo_init: StereoModel,
    left_images: Optional[Sequence[np.ndarray]] = None,
    right_images: Optional[Sequence[np.ndarray]] = None,
    correspondences: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    optimize_translation_dir: bool = True,
) -> StereoTargetlessResult:
    """Refine stereo extrinsics ``(R, T/||T||)`` without a checkerboard using epipolar geometry.

    Preserves the metric baseline ``||T_init||`` (which cannot be observed from
    epipolar geometry alone without external metric scale such as LiDAR).

    Args:
        stereo_init: initial ``StereoModel`` (e.g. from ``nerian_camera_info.yaml``).
        left_images, right_images: synchronized stereo frames (if ``correspondences`` not given).
        correspondences: optional precomputed ``(n1, n2)`` normalized image coordinates.
        optimize_translation_dir: refine unit baseline direction (2 DOF) in addition to rotation (3 DOF).
    """
    if correspondences is not None:
        n1, n2 = correspondences
    else:
        if left_images is None or right_images is None:
            raise ValueError("Provide either (left_images, right_images) or correspondences.")
        n1, n2 = extract_stereo_correspondences(
            left_images, right_images, stereo_init.left, stereo_init.right
        )

    if n1.shape[0] < 16:
        raise RuntimeError(f"Insufficient stereo correspondences ({n1.shape[0]} < 16).")

    focal_px = 0.5 * (stereo_init.left.fx + stereo_init.right.fx)
    R0 = project_to_so3(stereo_init.R)
    t0 = stereo_init.T.astype(np.float64).copy()
    baseline = float(np.linalg.norm(t0))
    t0_unit = t0 / max(baseline, 1e-12)

    # Orthonormal tangent basis (u1, u2) perpendicular to t0_unit on S^2
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0_unit[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(t0_unit, ref)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(t0_unit, u1)

    init_res = _sampson_residuals_px(n1, n2, R0, t0, focal_px)
    init_epi_err = float(np.median(np.abs(init_res)))
    init_vdisp = _vertical_rectified_disparity_px(n1, n2, stereo_init)

    def _unpack(params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        R_cur = so3_exp(params[:3]) @ R0
        if optimize_translation_dir:
            dt_vec = params[3] * u1 + params[4] * u2
            t_dir = t0_unit + dt_vec
            t_dir = t_dir / np.linalg.norm(t_dir)
            t_cur = t_dir * baseline
        else:
            t_cur = t0
        return R_cur, t_cur

    def _residual(params: np.ndarray) -> np.ndarray:
        R_cur, t_cur = _unpack(params)
        return _sampson_residuals_px(n1, n2, R_cur, t_cur, focal_px)

    x0 = np.zeros(5 if optimize_translation_dir else 3, dtype=np.float64)
    opt = least_squares(_residual, x0, loss="huber", f_scale=1.5, max_nfev=300)
    R_opt, t_opt = _unpack(opt.x)

    fin_res = _sampson_residuals_px(n1, n2, R_opt, t_opt, focal_px)
    fin_epi_err = float(np.median(np.abs(fin_res)))

    size = (stereo_init.left.width, stereo_init.left.height)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        stereo_init.left.K,
        stereo_init.left.dist,
        stereo_init.right.K,
        stereo_init.right.dist,
        size,
        R_opt,
        np.asarray(t_opt, dtype=np.float64).reshape(3, 1),
        alpha=0,
    )
    stereo_opt = StereoModel(
        left=stereo_init.left.copy(),
        right=stereo_init.right.copy(),
        R=R_opt,
        T=t_opt,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        reprojection_error=fin_epi_err,
    )
    fin_vdisp = _vertical_rectified_disparity_px(n1, n2, stereo_opt)

    return StereoTargetlessResult(
        stereo=stereo_opt,
        initial_epipolar_err_px=init_epi_err,
        final_epipolar_err_px=fin_epi_err,
        initial_vert_disparity_px=init_vdisp,
        final_vert_disparity_px=fin_vdisp,
        num_inliers=int(n1.shape[0]),
        delta_from_init=se3_error(stereo_opt.T_right_left, stereo_init.T_right_left),
    )
