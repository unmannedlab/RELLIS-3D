"""Neural stereo evaluation and LiDAR-stereo fusion for RELLIS-3D.

Provides:
- Unified stereo rectification and z-buffered LiDAR projection into the rectified
  Nerian Karmin2 left camera frame.
- Pluggable stereo disparity backends:
    * OpenCV StereoSGBM (classical baseline)
    * ONNX Runtime CUDA/CPU neural stereo (FoundationStereo-S/L, RAFT-Stereo,
      BridgeDepth, or custom ONNX models)
- Principled LiDAR-stereo fusion methods operating in disparity space (d = fB / Z):
    1. Occlusion-aware visibility + Huber-IRLS outlier rejection
    2. Global Affine Disparity Alignment (corrects micro-convergence & scale drift)
    3. Fast Multi-Scale Edge-Aware Normalized Residual Fusion (real-time)
    4. Edge-Weighted Screened Poisson Disparity Fusion (globally optimal SPD
       gradient-domain fusion preserving sharp neural stereo edges)
    5. Sparse LiDAR-only completion baseline (for ablation)
- Dense RGB-D projection from rectified Nerian stereo into the Basler RGB frame.
- Standard stereo/depth evaluation metrics and zero-leakage cross-sensor /
  Ouster scanline-holdout protocols.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import time

import cv2
import numpy as np

from .geometry import CameraModel, PathLike, StereoModel, invert_se3, transform_points

try:
    import torch as _torch

    _HAS_CUDA_TORCH = bool(_torch.cuda.is_available())
except Exception:
    _torch = None
    _HAS_CUDA_TORCH = False


def _solve_grid_pcg(
    diag: np.ndarray,
    wh: np.ndarray,
    wv: np.ndarray,
    rhs: np.ndarray,
    rtol: float = 1e-3,
    maxiter: int = 120,
    use_gpu: bool = True,
) -> np.ndarray:
    """Matrix-free Jacobi-preconditioned Conjugate Gradient for 4-connected 2D SPD grid.

    Solves ``(diag + L_w) u = rhs`` where ``wh`` (H, W-1) and ``wv`` (H-1, W) are
    non-negative horizontal/vertical edge weights. Uses PyTorch CUDA (~3-5 ms) when
    available, falling back to pure NumPy (~40-80 ms) with zero sparse matrix overhead.
    """
    if use_gpu and _HAS_CUDA_TORCH and _torch is not None:
        dev = _torch.device("cuda")
        d_t = _torch.as_tensor(diag, dtype=_torch.float32, device=dev)
        wh_t = _torch.as_tensor(wh, dtype=_torch.float32, device=dev)
        wv_t = _torch.as_tensor(wv, dtype=_torch.float32, device=dev)
        b_t = _torch.as_tensor(rhs, dtype=_torch.float32, device=dev)
        minv = 1.0 / _torch.clamp(d_t, min=1e-8)

        u = _torch.zeros_like(b_t)
        r = b_t.clone()
        z = minv * r
        p = z.clone()
        rz = _torch.sum(r * z)
        b_norm2 = _torch.sum(b_t * b_t)
        if float(b_norm2.item()) < 1e-12:
            return np.zeros_like(rhs, dtype=np.float32)
        tol2 = (rtol * rtol) * b_norm2

        ap = _torch.empty_like(p)
        for it in range(maxiter):
            ap.copy_(d_t * p)
            ap[:, :-1] -= wh_t * p[:, 1:]
            ap[:, 1:] -= wh_t * p[:, :-1]
            ap[:-1, :] -= wv_t * p[1:, :]
            ap[1:, :] -= wv_t * p[:-1, :]

            pap = _torch.sum(p * ap)
            alpha = rz / _torch.clamp(pap, min=1e-12)
            u.add_(p, alpha=alpha)
            r.sub_(ap, alpha=alpha)
            if (it + 1) % 10 == 0:
                if float(_torch.sum(r * r).item()) <= float(tol2.item()):
                    break
            z.copy_(minv * r)
            rz_new = _torch.sum(r * z)
            beta = rz_new / _torch.clamp(rz, min=1e-12)
            p.mul_(beta).add_(z)
            rz = rz_new
        return u.detach().cpu().numpy().astype(np.float32)

    # Pure NumPy float64 fallback
    d_n = np.asarray(diag, dtype=np.float64)
    wh_n = np.asarray(wh, dtype=np.float64)
    wv_n = np.asarray(wv, dtype=np.float64)
    b_n = np.asarray(rhs, dtype=np.float64)
    b_norm2 = float(np.sum(b_n * b_n))
    if b_norm2 < 1e-14:
        return np.zeros_like(rhs, dtype=np.float32)
    tol2 = (rtol * rtol) * b_norm2
    minv = 1.0 / np.maximum(d_n, 1e-8)

    u = np.zeros_like(b_n)
    r = b_n.copy()
    z = minv * r
    p = z.copy()
    rz = float(np.sum(r * z))

    for it in range(maxiter):
        ap = d_n * p
        ap[:, :-1] -= wh_n * p[:, 1:]
        ap[:, 1:] -= wh_n * p[:, :-1]
        ap[:-1, :] -= wv_n * p[1:, :]
        ap[1:, :] -= wv_n * p[:-1, :]

        pap = float(np.sum(p * ap))
        if pap <= 1e-14:
            break
        alpha = rz / pap
        u += alpha * p
        r -= alpha * ap
        if (it + 1) % 10 == 0 and float(np.sum(r * r)) <= tol2:
            break
        z = minv * r
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / max(rz, 1e-14)) * p
        rz = rz_new
    return u.astype(np.float32)


# ---------------------------------------------------------------------------
# Rectification & Z-Buffered LiDAR Projection
# ---------------------------------------------------------------------------


class StereoRectifier:
    """Precomputed rectification maps and metric projection utilities for a stereo rig."""

    def __init__(self, stereo: StereoModel) -> None:
        self.stereo = stereo
        self.width = int(stereo.left.width)
        self.height = int(stereo.left.height)
        size = (self.width, self.height)

        self.map1_l, self.map2_l = cv2.initUndistortRectifyMap(
            stereo.left.K, stereo.left.dist, stereo.R1, stereo.P1, size, cv2.CV_32FC1
        )
        self.map1_r, self.map2_r = cv2.initUndistortRectifyMap(
            stereo.right.K, stereo.right.dist, stereo.R2, stereo.P2, size, cv2.CV_32FC1
        )
        # Rectified left camera model (zero distortion, focal = P1[0,0])
        self.cam_rect = CameraModel(
            fx=float(stereo.P1[0, 0]),
            fy=float(stereo.P1[1, 1]),
            cx=float(stereo.P1[0, 2]),
            cy=float(stereo.P1[1, 2]),
            width=self.width,
            height=self.height,
        )
        # Disparity-to-depth constant: Z = fB / d
        self.fB = float(abs(stereo.P2[0, 3]))
        self.focal_px = float(stereo.P1[0, 0])
        self.baseline_m = float(self.fB / max(self.focal_px, 1e-6))

    def rectify(
        self, img_left: np.ndarray, img_right: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Undistort and rectify a stereo image pair."""
        rl = cv2.remap(img_left, self.map1_l, self.map2_l, cv2.INTER_LINEAR)
        rr = cv2.remap(img_right, self.map1_r, self.map2_r, cv2.INTER_LINEAR)
        return rl, rr

    def T_rect_from_lidar(self, T_left_lidar: np.ndarray) -> np.ndarray:
        """Transform from LiDAR frame to rectified left camera frame."""
        T_rect = np.eye(4, dtype=np.float64)
        T_rect[:3, :3] = self.stereo.R1 @ T_left_lidar[:3, :3]
        T_rect[:3, 3] = self.stereo.R1 @ T_left_lidar[:3, 3]
        return T_rect

    def project_lidar_to_rect(
        self,
        points_lidar: np.ndarray,
        T_left_lidar: np.ndarray,
        min_depth: float = 1.5,
        max_depth: float = 60.0,
    ) -> Dict[str, np.ndarray]:
        """Project LiDAR points into rectified left image with z-buffering.

        Returns a dict containing:
            * ``u``, ``v``: integer pixel coordinates of valid projected points
            * ``depth``: metric depth Z (m) of each valid point
            * ``disparity``: equivalent stereo disparity fB / Z (px)
            * ``depth_map``: (H, W) float32 z-buffered sparse depth map (0 = empty)
            * ``disp_map``: (H, W) float32 z-buffered sparse disparity map (0 = empty)
        """
        T_rect = self.T_rect_from_lidar(T_left_lidar)
        pts = np.asarray(points_lidar, dtype=np.float64)[:, :3]
        uv, z, valid = self.cam_rect.project(pts, T_rect, min_depth=min_depth, margin=1.0)
        keep = valid & (z < max_depth) & np.isfinite(z)

        depth_map = np.zeros((self.height, self.width), dtype=np.float32)
        disp_map = np.zeros((self.height, self.width), dtype=np.float32)
        if not np.any(keep):
            empty_i = np.zeros(0, dtype=np.int32)
            empty_f = np.zeros(0, dtype=np.float64)
            return {
                "u": empty_i,
                "v": empty_i,
                "depth": empty_f,
                "disparity": empty_f,
                "depth_map": depth_map,
                "disp_map": disp_map,
            }

        u = np.round(uv[keep, 0]).astype(np.int32)
        v = np.round(uv[keep, 1]).astype(np.int32)
        z_k = z[keep]
        in_bounds = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        u, v, z_k = u[in_bounds], v[in_bounds], z_k[in_bounds]

        # Z-buffer: process farthest-to-nearest so closest surface wins per pixel
        order = np.argsort(z_k)[::-1]
        u_s, v_s, z_s = u[order], v[order], z_k[order]
        depth_map[v_s, u_s] = z_s.astype(np.float32)

        nz = depth_map > 0.0
        disp_map[nz] = (self.fB / depth_map[nz]).astype(np.float32)
        vv, uu = np.where(nz)
        z_buf = depth_map[vv, uu].astype(np.float64)
        d_buf = disp_map[vv, uu].astype(np.float64)
        return {
            "u": uu.astype(np.int32),
            "v": vv.astype(np.int32),
            "depth": z_buf,
            "disparity": d_buf,
            "depth_map": depth_map,
            "disp_map": disp_map,
        }

    def disparity_to_depth(
        self, disp: np.ndarray, min_disp: float = 0.5, max_depth: float = 80.0
    ) -> np.ndarray:
        """Convert rectified disparity map (px) to metric depth map (m)."""
        d = np.asarray(disp, dtype=np.float32)
        depth = np.zeros_like(d, dtype=np.float32)
        ok = np.isfinite(d) & (d >= min_disp)
        depth[ok] = np.clip(self.fB / d[ok], 0.0, max_depth)
        return depth

    def depth_to_points_left(
        self,
        depth_map: np.ndarray,
        min_depth: float = 1.5,
        max_depth: float = 40.0,
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Back-project rectified depth map into unrectified left camera 3D points.

        Returns ``(pts_left (N,3), u_coords (N,), v_coords (N,))``.
        """
        d = depth_map[::stride, ::stride]
        h_s, w_s = d.shape
        vv, uu = np.mgrid[0:h_s, 0:w_s]
        uu = (uu * stride).astype(np.float64)
        vv = (vv * stride).astype(np.float64)
        valid = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)
        z = d[valid].astype(np.float64)
        u_v = uu[valid]
        v_v = vv[valid]
        x = (u_v - self.cam_rect.cx) * z / self.cam_rect.fx
        y = (v_v - self.cam_rect.cy) * z / self.cam_rect.fy
        pts_rect = np.column_stack([x, y, z])
        # p_rect = R1 @ p_left  =>  p_left = R1^T @ p_rect
        pts_left = pts_rect @ self.stereo.R1
        return pts_left, u_v.astype(np.int32), v_v.astype(np.int32)


# ---------------------------------------------------------------------------
# Stereo Disparity Backends
# ---------------------------------------------------------------------------


class SGBMStereoBackend:
    """Classical OpenCV StereoSGBM (3-way) backend."""

    def __init__(
        self,
        num_disparities: int = 96,
        block_size: int = 5,
        min_disparity: int = 1,
        uniqueness_ratio: int = 10,
    ) -> None:
        self.name = "sgbm"
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            uniquenessRatio=uniqueness_ratio,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def predict(
        self, rect_left: np.ndarray, rect_right: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        gl = (
            cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
            if rect_left.ndim == 3
            else rect_left
        )
        gr = (
            cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
            if rect_right.ndim == 3
            else rect_right
        )
        disp = self.sgbm.compute(gl, gr).astype(np.float32) / 16.0
        disp[disp < 0.5] = 0.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return disp, dt_ms


STEREO_MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "bridgedepth": {
        "repo_id": "iit-danieli-joint-lab/BridgeDepth_onnx",
        "filename": "bridge_eth3d_pretrain_opset17.onnx",
        "input_size": (1024, 640),
        "scale_mode": "0_255",
    },
    "fs_large": {
        "repo_id": "nvidia/c-foundationstereo-s",
        "filename": "onnx/legacy/deployable_foundation_stereo_l_dynamic.onnx",
        "input_size": None,
        "scale_mode": "0_1",
    },
    "foundation_stereo_l": {
        "repo_id": "nvidia/c-foundationstereo-s",
        "filename": "onnx/legacy/deployable_foundation_stereo_l_dynamic.onnx",
        "input_size": None,
        "scale_mode": "0_1",
    },
    "fs_small": {
        "repo_id": "nvidia/c-foundationstereo-s",
        "filename": "onnx/deployable_foundation_stereo_s_dynamic.onnx",
        "input_size": None,
        "scale_mode": "0_1",
    },
    "foundation_stereo_s": {
        "repo_id": "nvidia/c-foundationstereo-s",
        "filename": "onnx/deployable_foundation_stereo_s_dynamic.onnx",
        "input_size": None,
        "scale_mode": "0_1",
    },
    "raft": {
        "repo_id": "AXERA-TECH/RAFT-stereo",
        "filename": "ax650/raft_steoro384x1280_r4.onnx",
        "input_size": (1280, 384),
        "scale_mode": "0_255",
    },
    "raft_stereo": {
        "repo_id": "AXERA-TECH/RAFT-stereo",
        "filename": "ax650/raft_steoro384x1280_r4.onnx",
        "input_size": (1280, 384),
        "scale_mode": "0_255",
    },
}


def resolve_stereo_model(
    model_name: str,
    model_path: Optional[PathLike] = None,
    local_files_only: bool = False,
) -> Dict[str, object]:
    """Resolve a named neural stereo ONNX model (or explicit local path) to its config."""
    key = model_name.lower().strip()
    spec = dict(STEREO_MODEL_SPECS.get(key, {}))
    if model_path is not None:
        resolved = Path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Stereo ONNX model not found: {resolved}")
        spec.setdefault("input_size", None)
        spec.setdefault("scale_mode", ONNXStereoBackend.resolve_scale_mode(key, "auto"))
        spec["model_path"] = str(resolved)
        spec["model_type"] = key
        return spec

    if not spec:
        raise ValueError(
            f"Unknown stereo model '{model_name}'. Supported: {sorted(STEREO_MODEL_SPECS)} or pass model_path."
        )
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(
            repo_id=str(spec["repo_id"]),
            filename=str(spec["filename"]),
            local_files_only=True,
        )
    except Exception:
        if local_files_only:
            raise
        path = hf_hub_download(
            repo_id=str(spec["repo_id"]),
            filename=str(spec["filename"]),
        )
    spec["model_path"] = str(path)
    spec["model_type"] = key
    return spec


class ONNXStereoBackend:
    """ONNX Runtime CUDA/CPU neural stereo backend (BridgeDepth, FoundationStereo, RAFT-Stereo)."""

    @staticmethod
    def resolve_scale_mode(model_type: str, scale_mode: str = "auto") -> str:
        """Resolve input intensity normalization mode for a given neural stereo model."""
        if scale_mode != "auto":
            return scale_mode
        mt = model_type.lower()
        if "raft" in mt or "bridge" in mt:
            return "0_255"
        return "0_1"

    def __init__(
        self,
        model_path: PathLike,
        model_type: str = "foundation_stereo",
        input_size: Optional[Tuple[int, int]] = None,
        scale_mode: str = "auto",
        providers: Optional[Sequence[Union[str, Tuple[str, Dict[str, object]]]]] = None,
        device_id: Optional[int] = None,
    ) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass

        self.model_type = model_type.lower()
        self.name = model_type
        self.input_size = input_size  # (W, H) or None for dynamic padding
        self.scale_mode = self.resolve_scale_mode(self.model_type, scale_mode)
        if providers is not None:
            prov = list(providers)
        elif device_id is not None:
            prov = [("CUDAExecutionProvider", {"device_id": int(device_id)}), "CPUExecutionProvider"]
        else:
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=prov)
        self.in_names = [inp.name for inp in self.session.get_inputs()]
        self.in_shapes = [inp.shape for inp in self.session.get_inputs()]
        self.out_name = self.session.get_outputs()[0].name

        # Infer fixed spatial dimensions from ONNX graph if present
        if self.input_size is None:
            s0 = self.in_shapes[0]
            if len(s0) == 4 and isinstance(s0[2], int) and isinstance(s0[3], int):
                self.input_size = (int(s0[3]), int(s0[2]))  # (W, H)

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr.ndim == 3 else np.repeat(img_bgr[..., None], 3, axis=2)
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
        mode = self.scale_mode
        if mode == "0_1":
            x /= 255.0
        elif mode == "imagenet":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
            x = (x / 255.0 - mean) / std
        return x

    def predict(
        self, rect_left: np.ndarray, rect_right: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        h_orig, w_orig = rect_left.shape[:2]
        t0 = time.perf_counter()

        if self.input_size is not None:
            w_in, h_in = self.input_size
            il = cv2.resize(rect_left, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
            ir = cv2.resize(rect_right, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
            x1, x2 = self._preprocess(il), self._preprocess(ir)
            out = self.session.run([self.out_name], {self.in_names[0]: x1, self.in_names[1]: x2})[0]
            disp_raw = np.squeeze(out).astype(np.float32)
            if np.nanmedian(disp_raw) < 0.0:
                disp_raw = -disp_raw
            disp = cv2.resize(disp_raw, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR) * (
                float(w_orig) / float(w_in)
            )
        else:
            pad_h = (32 - (h_orig % 32)) % 32
            pad_w = (32 - (w_orig % 32)) % 32
            il = cv2.copyMakeBorder(rect_left, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            ir = cv2.copyMakeBorder(rect_right, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            x1, x2 = self._preprocess(il), self._preprocess(ir)
            out = self.session.run([self.out_name], {self.in_names[0]: x1, self.in_names[1]: x2})[0]
            disp_raw = np.squeeze(out).astype(np.float32)[:h_orig, :w_orig]
            if np.nanmedian(disp_raw) < 0.0:
                disp_raw = -disp_raw
            disp = disp_raw

        disp = np.where(np.isfinite(disp) & (disp > 0.0), disp, 0.0).astype(np.float32)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return disp, dt_ms


# ---------------------------------------------------------------------------
# LiDAR-Stereo Fusion Methods (in Disparity Space)
# ---------------------------------------------------------------------------


@dataclass
class FusionStats:
    method: str
    affine_scale: float
    affine_bias_px: float
    n_lidar_raw: int
    n_lidar_inliers: int
    n_lidar_rejected: int
    runtime_ms: float


def filter_and_align_lidar_disparity(
    disp_stereo: np.ndarray,
    disp_lidar: np.ndarray,
    min_disp: float = 0.5,
    occlusion_margin_px: float = 3.0,
    use_visibility_filter: bool = True,
    regularize_scale: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], int, int]:
    """Filter LiDAR-camera parallax occlusions and fit Huber-robust affine stereo alignment.

    Returns ``(disp_aligned, lidar_inlier_mask, (scale_a, bias_b), n_raw, n_inliers)``.
    """
    ds = np.asarray(disp_stereo, dtype=np.float64)
    dl = np.asarray(disp_lidar, dtype=np.float64)
    raw_mask = np.isfinite(dl) & (dl >= min_disp)
    n_raw = int(np.count_nonzero(raw_mask))

    if n_raw < 15:
        return ds.astype(np.float32), raw_mask, (1.0, 0.0), n_raw, n_raw

    # 1. LiDAR local foreground visibility filter (rejects background beams peeking
    #    through foreground vegetation/poles due to 31 cm Ouster-to-Nerian baseline)
    vis_mask = raw_mask.copy()
    if use_visibility_filter:
        kernel = np.ones((5, 5), np.uint8)
        dl_max = cv2.dilate(dl.astype(np.float32), kernel).astype(np.float64)
        occluded = raw_mask & ((dl_max - dl) > np.maximum(3.5, 0.22 * dl_max))
        vis_mask &= ~occluded

    overlap = vis_mask & np.isfinite(ds) & (ds >= min_disp)
    if np.count_nonzero(overlap) < 15:
        return ds.astype(np.float32), vis_mask, (1.0, 0.0), n_raw, int(np.count_nonzero(vis_mask))

    x = ds[overlap]
    y = dl[overlap]

    # 2. Huber IRLS affine fit: y ~ a * x + b, lightly regularized around a = 1.0
    a, b = 1.0, float(np.median(y - x))
    for _ in range(8):
        resid = y - (a * x + b)
        mad = float(np.median(np.abs(resid - np.median(resid))))
        delta = max(0.75, 1.4826 * mad * 1.5)
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
        # Weighted normal equations with gentle ridge on (a - 1)
        sw = float(np.sum(w))
        sx = float(np.sum(w * x))
        sy = float(np.sum(w * y))
        sxx = float(np.sum(w * x * x))
        sxy = float(np.sum(w * x * y))
        reg = regularize_scale * sw
        A = np.array([[sxx + reg, sx], [sx, sw + 1e-6]], dtype=np.float64)
        rhs = np.array([sxy + reg * 1.0, sy], dtype=np.float64)
        sol = np.linalg.solve(A, rhs)
        a = float(np.clip(sol[0], 0.85, 1.15))
        b = float(np.clip(sol[1], -6.0, 6.0))

    disp_aligned = np.where(ds >= min_disp, np.maximum(a * ds + b, 0.25), 0.0)

    # 3. Asymmetric cross-modal outlier rejection:
    #    - Background LiDAR beams peeking behind foreground stereo (d_L << d_0, negative
    #      residual) are parallax occlusions due to the 31 cm vertical LiDAR-camera offset
    #      and are rejected tightly.
    #    - Foreground LiDAR returns where stereo predicted background or fell inside the
    #      left non-overlapping stereo blind strip (u < d_L, positive residual) are real
    #      obstacles stereo missed and are preserved!
    resid_map = dl - disp_aligned
    r_ov = resid_map[overlap]
    mad_final = max(0.35, 1.4826 * float(np.median(np.abs(r_ov - np.median(r_ov)))))
    thresh_bg = max(occlusion_margin_px, 3.5 * mad_final)
    thresh_fg = max(12.0, 8.0 * mad_final)
    h_img, w_img = dl.shape
    uu_grid = np.broadcast_to(np.arange(w_img, dtype=np.float64)[None, :], (h_img, w_img))
    in_left_blind = uu_grid < (dl + 4.0)
    inlier_mask = vis_mask & (
        (~(np.isfinite(ds) & (ds >= min_disp)))
        | in_left_blind
        | (resid_map >= -thresh_bg)
    )
    n_inliers = int(np.count_nonzero(inlier_mask))
    return disp_aligned.astype(np.float32), inlier_mask, (a, b), n_raw, n_inliers


def fuse_affine_disparity(
    disp_stereo: np.ndarray,
    disp_lidar: np.ndarray,
    min_disp: float = 0.5,
) -> Tuple[np.ndarray, FusionStats]:
    """Method 1: Global Huber-robust affine disparity recalibration from sparse LiDAR."""
    t0 = time.perf_counter()
    d0, inlier_mask, (a, b), n_raw, n_in = filter_and_align_lidar_disparity(
        disp_stereo, disp_lidar, min_disp=min_disp
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    stats = FusionStats(
        method="affine",
        affine_scale=a,
        affine_bias_px=b,
        n_lidar_raw=n_raw,
        n_lidar_inliers=n_in,
        n_lidar_rejected=n_raw - n_in,
        runtime_ms=dt_ms,
    )
    return d0, stats


def fuse_multiscale_residual(
    disp_stereo: np.ndarray,
    disp_lidar: np.ndarray,
    rect_img: np.ndarray,
    scales: Sequence[int] = (1, 2, 4, 8),
    prior_weight: float = 0.08,
    min_disp: float = 0.5,
) -> Tuple[np.ndarray, FusionStats]:
    """Method 2: Fast multi-scale normalized residual fusion (real-time, <10 ms).

    Computes sparse disparity residuals ``r = d_lidar - d_affine`` at inlier LiDAR
    pixels and performs normalized multi-scale Gaussian splatting with disparity-edge
    damping so residuals propagate smoothly across terrain while decaying to 0 in
    unmeasured regions (e.g., sky).
    """
    t0 = time.perf_counter()
    d0, inlier_mask, (a, b), n_raw, n_in = filter_and_align_lidar_disparity(
        disp_stereo, disp_lidar, min_disp=min_disp
    )
    h, w = d0.shape
    if n_in < 10:
        stats = FusionStats("multiscale_residual", a, b, n_raw, n_in, n_raw - n_in, (time.perf_counter() - t0) * 1000.0)
        return d0, stats

    valid_s = d0 >= min_disp
    m_use = inlier_mask & valid_s
    r_sparse = np.zeros((h, w), dtype=np.float32)
    w_sparse = np.zeros((h, w), dtype=np.float32)
    r_sparse[m_use] = (disp_lidar[m_use] - d0[m_use]).astype(np.float32)
    # Weight far-range LiDAR slightly stronger (small disparity => stereo has larger dZ)
    w_sparse[m_use] = np.clip(10.0 / np.maximum(disp_lidar[m_use], 2.0), 0.5, 4.0).astype(np.float32)

    # Multi-scale normalized convolution pyramid (coarse-to-fine residual blending)
    num_acc = np.zeros((h, w), dtype=np.float32)
    den_acc = np.full((h, w), float(prior_weight), dtype=np.float32)

    for s in scales:
        ws = max(16, w // s)
        hs = max(16, h // s)
        num_s = cv2.resize(r_sparse * w_sparse, (ws, hs), interpolation=cv2.INTER_AREA)
        den_s = cv2.resize(w_sparse, (ws, hs), interpolation=cv2.INTER_AREA)
        ksize = 7 if s >= 4 else 5
        num_s = cv2.GaussianBlur(num_s, (ksize, ksize), 0)
        den_s = cv2.GaussianBlur(den_s, (ksize, ksize), 0)
        scale_w = 1.0 / float(s)
        num_acc += scale_w * cv2.resize(num_s, (w, h), interpolation=cv2.INTER_LINEAR)
        den_acc += scale_w * cv2.resize(den_s, (w, h), interpolation=cv2.INTER_LINEAR)

    r_dense = num_acc / np.maximum(den_acc, 1e-4)
    # Edge-preserving refinement via joint-like bilateral filter on the residual
    r_dense = cv2.bilateralFilter(r_dense.astype(np.float32), d=7, sigmaColor=1.5, sigmaSpace=7.0)
    # Clamp residual asymmetrically: allow large positive foreground corrections where
    # stereo missed an obstacle, while bounding negative background shifts.
    r_dense = np.clip(r_dense, -10.0, 80.0)
    fused = np.where(valid_s, np.maximum(d0 + r_dense, 0.25), 0.0).astype(np.float32)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    stats = FusionStats("multiscale_residual", a, b, n_raw, n_in, n_raw - n_in, dt_ms)
    return fused, stats


def fuse_screened_poisson(
    disp_stereo: np.ndarray,
    disp_lidar: np.ndarray,
    rect_img: np.ndarray,
    lambda_smooth: float = 12.0,
    w_lidar: float = 8.0,
    w_prior: float = 0.02,
    sigma_img: float = 20.0,
    sigma_disp: float = 1.25,
    downsample: int = 2,
    min_disp: float = 0.5,
    cg_tol: float = 1e-4,
    cg_maxiter: int = 200,
) -> Tuple[np.ndarray, FusionStats]:
    """Method 3: Edge-Weighted Screened Poisson Disparity Fusion (globally optimal SPD).

    Solves for the dense residual field ``u = d - d0`` minimizing:
        sum_{p in Omega_L} w_L(p) (u_p - r_p)^2
      + sum_p              w_S    u_p^2
      + lambda * sum_{(p,q)} w_{pq} (u_p - u_q)^2

    Because it solves directly for ``u = d - d0``, full-resolution stereo gradients
    (sharp object boundaries and fine off-road foliage) are preserved identically when
    ``u`` is added back to ``d0``, while ``w_{pq}`` stops residual diffusion cleanly
    across both image edges and stereo disparity discontinuities.
    """
    t0 = time.perf_counter()
    d0, inlier_mask, (a, b), n_raw, n_in = filter_and_align_lidar_disparity(
        disp_stereo, disp_lidar, min_disp=min_disp
    )
    h, w = d0.shape
    if n_in < 10:
        stats = FusionStats("screened_poisson", a, b, n_raw, n_in, n_raw - n_in, (time.perf_counter() - t0) * 1000.0)
        return d0, stats

    valid_s = d0 >= min_disp
    gray = (
        cv2.cvtColor(rect_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if rect_img.ndim == 3
        else rect_img.astype(np.float32)
    )

    # Optionally solve on half-resolution grid (400x296) for ~4x speedup while
    # preserving 100% of full-resolution neural stereo gradients in d0!
    ds_f = max(1, int(downsample))
    hs = h // ds_f
    ws = w // ds_f

    if ds_f > 1:
        d0_s = cv2.resize(d0, (ws, hs), interpolation=cv2.INTER_AREA)
        gray_s = cv2.resize(gray, (ws, hs), interpolation=cv2.INTER_AREA)
        # Splat inlier LiDAR residuals into coarse grid (only where stereo prior exists
        # so sparse SGBM holes do not inject artificial d_L - 0 spikes)
        vy, vx = np.where(inlier_mask & valid_s)
        cy = np.clip(vy // ds_f, 0, hs - 1)
        cx = np.clip(vx // ds_f, 0, ws - 1)
        r_vals = (disp_lidar[vy, vx] - d0[vy, vx]).astype(np.float64)
        # Stronger weight for far-range LiDAR points where stereo dZ grows as Z^2
        w_vals = w_lidar * np.clip(12.0 / np.maximum(disp_lidar[vy, vx], 2.0), 0.7, 3.5)
        r_num = np.zeros((hs, ws), dtype=np.float64)
        w_den = np.zeros((hs, ws), dtype=np.float64)
        np.add.at(r_num, (cy, cx), w_vals * r_vals)
        np.add.at(w_den, (cy, cx), w_vals)
        has_l = w_den > 0.0
        r_grid = np.zeros((hs, ws), dtype=np.float64)
        r_grid[has_l] = r_num[has_l] / w_den[has_l]
        wl_grid = np.minimum(w_den, w_lidar * 6.0)
    else:
        d0_s = d0.astype(np.float64)
        gray_s = gray.astype(np.float64)
        has_l = inlier_mask & valid_s
        r_grid = np.zeros((hs, ws), dtype=np.float64)
        wl_grid = np.zeros((hs, ws), dtype=np.float64)
        r_grid[has_l] = (disp_lidar[has_l] - d0[has_l]).astype(np.float64)
        wl_grid[has_l] = w_lidar * np.clip(12.0 / np.maximum(disp_lidar[has_l], 2.0), 0.7, 3.5)

    # Edge-stopping affinities w_{pq} on 4-connected grid
    inv_2si2 = 1.0 / (2.0 * sigma_img * sigma_img)
    inv_2sd2 = 1.0 / (2.0 * sigma_disp * sigma_disp)

    # Horizontal edges: (y, x) <-> (y, x+1)
    dI_h = gray_s[:, 1:] - gray_s[:, :-1]
    dd_h = d0_s[:, 1:] - d0_s[:, :-1]
    wh = lambda_smooth * np.exp(-(dI_h * dI_h) * inv_2si2 - (dd_h * dd_h) * inv_2sd2)
    # Prevent coupling invalid/sky pixels strongly with valid pixels
    wh = np.maximum(wh, 1e-4)

    # Vertical edges: (y, x) <-> (y+1, x)
    dI_v = gray_s[1:, :] - gray_s[:-1, :]
    dd_v = d0_s[1:, :] - d0_s[:-1, :]
    wv = lambda_smooth * np.exp(-(dI_v * dI_v) * inv_2si2 - (dd_v * dd_v) * inv_2sd2)
    wv = np.maximum(wv, 1e-4)

    diag = np.full((hs, ws), float(w_prior), dtype=np.float64) + wl_grid
    diag[:, :-1] += wh
    diag[:, 1:] += wh
    diag[:-1, :] += wv
    diag[1:, :] += wv
    rhs = wl_grid * r_grid

    u_raw = _solve_grid_pcg(diag, wh, wv, rhs, rtol=max(cg_tol, 1e-3), maxiter=cg_maxiter)
    u_grid = np.clip(u_raw, -12.0, 96.0).astype(np.float32)

    if ds_f > 1:
        u_full = cv2.resize(u_grid, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        u_full = u_grid

    # Also allow fused disparity in regions where LiDAR observed a surface even if raw stereo was 0
    fused = np.where(valid_s | (u_full > 1.0), np.maximum(d0 + u_full, 0.25), 0.0).astype(np.float32)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    stats = FusionStats("screened_poisson", a, b, n_raw, n_in, n_raw - n_in, dt_ms)
    return fused, stats


def fuse_lidar_only_completion(
    disp_lidar: np.ndarray,
    rect_img: np.ndarray,
    lambda_smooth: float = 8.0,
    sigma_img: float = 18.0,
    downsample: int = 2,
    min_disp: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """LiDAR-only image-guided completion baseline (no stereo disparity used).

    Solves an image-edge-weighted harmonic interpolation of sparse LiDAR disparity
    within the convex vertical hull of LiDAR returns, providing an apples-to-apples
    ablation proving the value of neural stereo priors.
    """
    t0 = time.perf_counter()
    h, w = disp_lidar.shape
    raw_mask = np.isfinite(disp_lidar) & (disp_lidar >= min_disp)
    if np.count_nonzero(raw_mask) < 20:
        return np.zeros((h, w), dtype=np.float32), (time.perf_counter() - t0) * 1000.0

    # Visibility filter (same as fusion methods for fair comparison)
    dl_max = cv2.dilate(disp_lidar.astype(np.float32), np.ones((5, 5), np.uint8))
    vis_mask = raw_mask & ~((dl_max - disp_lidar) > np.maximum(3.5, 0.22 * dl_max))

    gray = (
        cv2.cvtColor(rect_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if rect_img.ndim == 3
        else rect_img.astype(np.float32)
    )
    ds_f = max(1, int(downsample))
    hs, ws = h // ds_f, w // ds_f
    gray_s = cv2.resize(gray, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.float64)

    vy, vx = np.where(vis_mask)
    cy = np.clip(vy // ds_f, 0, hs - 1)
    cx = np.clip(vx // ds_f, 0, ws - 1)
    d_num = np.zeros((hs, ws), dtype=np.float64)
    w_den = np.zeros((hs, ws), dtype=np.float64)
    np.add.at(d_num, (cy, cx), disp_lidar[vy, vx])
    np.add.at(w_den, (cy, cx), 1.0)
    has_l = w_den > 0.0
    d_grid = np.zeros((hs, ws), dtype=np.float64)
    d_grid[has_l] = d_num[has_l] / w_den[has_l]
    wl_grid = np.where(has_l, 20.0, 0.0)

    inv_2si2 = 1.0 / (2.0 * sigma_img * sigma_img)
    dI_h = gray_s[:, 1:] - gray_s[:, :-1]
    dI_v = gray_s[1:, :] - gray_s[:-1, :]
    wh = np.maximum(lambda_smooth * np.exp(-(dI_h * dI_h) * inv_2si2), 1e-3)
    wv = np.maximum(lambda_smooth * np.exp(-(dI_v * dI_v) * inv_2si2), 1e-3)

    diag = np.full((hs, ws), 1e-4, dtype=np.float64) + wl_grid
    diag[:, :-1] += wh
    diag[:, 1:] += wh
    diag[:-1, :] += wv
    diag[1:, :] += wv
    rhs = wl_grid * d_grid
    sol = _solve_grid_pcg(diag, wh, wv, rhs, rtol=1e-3, maxiter=180)
    d_full = cv2.resize(sol.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d_full = np.maximum(d_full, 0.25)
    return d_full, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Dense RGB-D Projection into Basler Camera Frame
# ---------------------------------------------------------------------------


def project_depth_to_basler(
    depth_rect_nerian: np.ndarray,
    rectifier: StereoRectifier,
    T_basler_nerian_left: np.ndarray,
    basler_cam: CameraModel,
    min_depth: float = 1.5,
    max_depth: float = 40.0,
    splat_radius: Optional[int] = None,
) -> np.ndarray:
    """Warp dense metric depth from rectified Nerian Left into Basler RGB (1920x1200).

    Uses exact 3D back-projection + z-buffering (closest surface wins) and angular-ratio
    aware splatting (default auto-computed from focal length ratio, e.g., radius=2 for
    Basler 2795px vs Nerian 670px) so the resulting depth map is dense and aligns
    pixel-for-pixel with RELLIS-3D's Basler images and 2D semantic annotations.
    """
    if splat_radius is None:
        splat_radius = max(1, int(np.ceil(0.5 * basler_cam.fx / max(rectifier.cam_rect.fx, 1.0))))
    pts_left, _, _ = rectifier.depth_to_points_left(
        depth_rect_nerian, min_depth=min_depth, max_depth=max_depth, stride=1
    )
    depth_basler = np.zeros((basler_cam.height, basler_cam.width), dtype=np.float32)
    if pts_left.shape[0] == 0:
        return depth_basler

    uv, z_b, valid = basler_cam.project(pts_left, T_basler_nerian_left, min_depth=min_depth, margin=0.0)
    keep = valid & (z_b < max_depth) & np.isfinite(z_b)
    if not np.any(keep):
        return depth_basler

    u = np.round(uv[keep, 0]).astype(np.int32)
    v = np.round(uv[keep, 1]).astype(np.int32)
    zk = z_b[keep].astype(np.float32)
    ok = (u >= 0) & (u < basler_cam.width) & (v >= 0) & (v < basler_cam.height)
    u, v, zk = u[ok], v[ok], zk[ok]

    # Z-buffer farthest-to-nearest
    order = np.argsort(zk)[::-1]
    u, v, zk = u[order], v[order], zk[order]
    if splat_radius <= 0:
        depth_basler[v, u] = zk
    else:
        for dv in range(-splat_radius, splat_radius + 1):
            vv = np.clip(v + dv, 0, basler_cam.height - 1)
            for du in range(-splat_radius, splat_radius + 1):
                uu = np.clip(u + du, 0, basler_cam.width - 1)
                depth_basler[vv, uu] = zk
        # Exact center pixels always override splat neighbors
        depth_basler[v, u] = zk
    return depth_basler


# ---------------------------------------------------------------------------
# Ouster Ring Splitting (for Zero-Leakage Scanline-Holdout Evaluation)
# ---------------------------------------------------------------------------


def split_ouster_rings(
    os1_points: np.ndarray, keep_every: int = 2, phase: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Split an Ouster OS1-64 scan into (input_points, heldout_points) by laser ring.

    For ordered ``(64*2048, C)`` or ``(64*1024, C)`` scans, uses exact hardware ring
    index ``row = idx // n_cols``. For unordered scans, falls back to 64-bin elevation
    angle quantization.
    """
    n = os1_points.shape[0]
    if n in (64 * 2048, 64 * 1024):
        n_cols = n // 64
        rings = (np.arange(n, dtype=np.int32) // n_cols)
    else:
        xyz = os1_points[:, :3]
        xy = np.hypot(xyz[:, 0], xyz[:, 1])
        elev = np.degrees(np.arctan2(xyz[:, 2], np.maximum(xy, 1e-6)))
        # Ouster OS1-64 vertical FOV ~ [-16.6, +16.6] deg
        rings = np.clip(np.round((elev + 16.6) / 33.2 * 63.0).astype(np.int32), 0, 63)

    in_mask = (rings % keep_every) == (phase % keep_every)
    return os1_points[in_mask], os1_points[~in_mask]


# ---------------------------------------------------------------------------
# Quantitative Evaluation Metrics
# ---------------------------------------------------------------------------


def evaluate_disparity_against_gt(
    disp_pred: np.ndarray,
    gt_proj: Dict[str, np.ndarray],
    fB: float,
    range_bins: Sequence[Tuple[float, float]] = ((1.5, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 40.0)),
    max_eval_depth: float = 40.0,
    occlusion_clip_m: Optional[float] = None,
) -> Dict[str, object]:
    """Evaluate a dense predicted disparity map against projected LiDAR ground truth."""
    u = gt_proj["u"]
    v = gt_proj["v"]
    z_gt = gt_proj["depth"]
    d_gt = gt_proj["disparity"]

    in_range = (z_gt >= 1.5) & (z_gt <= max_eval_depth)
    u, v, z_gt, d_gt = u[in_range], v[in_range], z_gt[in_range], d_gt[in_range]
    n_total = int(z_gt.size)
    if n_total == 0:
        return {"n_gt": 0, "n_valid": 0}

    d_p = disp_pred[v, u].astype(np.float64)
    valid = np.isfinite(d_p) & (d_p >= 0.5)
    n_valid = int(np.count_nonzero(valid))
    coverage = 100.0 * n_valid / float(n_total)
    if n_valid == 0:
        return {"n_gt": n_total, "n_valid": 0, "coverage_pct": 0.0}

    dp = d_p[valid]
    dg = d_gt[valid]
    zg = z_gt[valid]
    zp = np.clip(fB / dp, 0.1, 200.0)

    if occlusion_clip_m is not None:
        keep = np.abs(zp - zg) < occlusion_clip_m
        dp, dg, zg, zp = dp[keep], dg[keep], zg[keep], zp[keep]

    def _summarize(dp_: np.ndarray, dg_: np.ndarray, zp_: np.ndarray, zg_: np.ndarray) -> Dict[str, float]:
        if zg_.size == 0:
            return {"n": 0}
        dd = dp_ - dg_
        abs_dd = np.abs(dd)
        dz = zp_ - zg_
        abs_dz = np.abs(dz)
        ratio = np.maximum(zp_ / zg_, zg_ / zp_)
        return {
            "n": int(zg_.size),
            "epe_px": round(float(np.mean(abs_dd)), 4),
            "med_disp_err_px": round(float(np.median(abs_dd)), 4),
            "signed_disp_bias_px": round(float(np.median(dd)), 4),
            "bad_1px_pct": round(float(100.0 * np.mean(abs_dd > 1.0)), 2),
            "bad_3px_pct": round(float(100.0 * np.mean(abs_dd > 3.0)), 2),
            "mae_m": round(float(np.mean(abs_dz)), 4),
            "med_err_m": round(float(np.median(abs_dz)), 4),
            "rmse_m": round(float(np.sqrt(np.mean(dz * dz))), 4),
            "abs_rel": round(float(np.mean(abs_dz / zg_)), 4),
            "delta_105_pct": round(float(100.0 * np.mean(ratio < 1.05)), 2),
            "delta_110_pct": round(float(100.0 * np.mean(ratio < 1.10)), 2),
            "delta_125_pct": round(float(100.0 * np.mean(ratio < 1.25)), 2),
            "within_25cm_pct": round(float(100.0 * np.mean(abs_dz < 0.25)), 2),
            "within_50cm_pct": round(float(100.0 * np.mean(abs_dz < 0.50)), 2),
        }

    out: Dict[str, object] = {
        "n_gt": n_total,
        "n_valid": n_valid,
        "coverage_pct": round(coverage, 2),
        "overall": _summarize(dp, dg, zp, zg),
        "by_range": {},
    }
    for lo, hi in range_bins:
        mb = (zg >= lo) & (zg < hi)
        if np.any(mb):
            out["by_range"][f"{lo:.1f}-{hi:.1f}m"] = _summarize(dp[mb], dg[mb], zp[mb], zg[mb])
    return out


# ---------------------------------------------------------------------------
# Static Rig-Level Stereo Disparity Calibration (Zero Per-Frame Leakage)
# ---------------------------------------------------------------------------


def apply_static_disparity_affine(
    disp: np.ndarray,
    scale: float = 1.0,
    bias_px: float = 0.0,
    min_disp: float = 0.5,
) -> np.ndarray:
    """Apply fixed rig-level stereo disparity calibration ``d' = scale * d + bias_px``.

    Corrects constant physical horizontal convergence / indoor-to-outdoor focus shift
    with zero per-frame LiDAR usage. Invalid/sky pixels (``d < min_disp``) remain 0.
    """
    d = np.asarray(disp, dtype=np.float32)
    valid = np.isfinite(d) & (d >= min_disp)
    out = np.zeros_like(d, dtype=np.float32)
    if np.any(valid):
        out[valid] = np.maximum(float(scale) * d[valid] + float(bias_px), 0.25)
    return out


def fit_static_rig_affine(
    disp_stereo_list: Sequence[np.ndarray],
    disp_lidar_list: Sequence[np.ndarray],
    min_disp: float = 0.5,
    max_samples_per_frame: int = 8000,
    regularize_scale: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Fit a single global rig-level affine disparity calibration ``d_L ~ a * d_S + b``.

    Pools visibility-filtered LiDAR-stereo correspondences across multiple frames/sequences
    and solves Huber-IRLS regression.
    """
    rng = np.random.default_rng(seed)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    kernel = np.ones((5, 5), np.uint8)

    for ds_raw, dl_raw in zip(disp_stereo_list, disp_lidar_list):
        ds = np.asarray(ds_raw, dtype=np.float64)
        dl = np.asarray(dl_raw, dtype=np.float64)
        raw_mask = np.isfinite(dl) & (dl >= min_disp) & np.isfinite(ds) & (ds >= min_disp)
        if np.count_nonzero(raw_mask) < 20:
            continue
        dl_max = cv2.dilate(dl.astype(np.float32), kernel).astype(np.float64)
        vis_mask = raw_mask & ~((dl_max - dl) > np.maximum(3.5, 0.22 * dl_max))
        x = ds[vis_mask]
        y = dl[vis_mask]
        if x.size == 0:
            continue
        if x.size > max_samples_per_frame:
            idx = rng.choice(x.size, size=max_samples_per_frame, replace=False)
            x, y = x[idx], y[idx]
        xs.append(x)
        ys.append(y)

    if not xs:
        return {"scale": 1.0, "bias_px": 0.0, "n_points": 0, "mad_px": 0.0}

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    a, b = 1.0, float(np.median(y_all - x_all))
    mad = 1.0
    for _ in range(12):
        resid = y_all - (a * x_all + b)
        mad = float(np.median(np.abs(resid - np.median(resid))))
        delta = max(0.5, 1.4826 * mad * 1.5)
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
        sw = float(np.sum(w))
        sx = float(np.sum(w * x_all))
        sy = float(np.sum(w * y_all))
        sxx = float(np.sum(w * x_all * x_all))
        sxy = float(np.sum(w * x_all * y_all))
        reg = regularize_scale * sw
        A = np.array([[sxx + reg, sx], [sx, sw + 1e-6]], dtype=np.float64)
        rhs = np.array([sxy + reg * 1.0, sy], dtype=np.float64)
        sol = np.linalg.solve(A, rhs)
        a = float(np.clip(sol[0], 0.85, 1.15))
        b = float(np.clip(sol[1], -6.0, 6.0))

    final_resid = np.abs(y_all - (a * x_all + b))
    return {
        "scale": round(a, 6),
        "bias_px": round(b, 4),
        "n_points": int(x_all.size),
        "mad_px": round(float(np.median(final_resid)), 4),
    }


# ---------------------------------------------------------------------------
# Standard 16-bit Millimeter PNG Depth I/O
# ---------------------------------------------------------------------------


def depth_to_uint16_mm(
    depth_m: np.ndarray,
    min_depth_m: float = 0.1,
    max_depth_m: float = 65.535,
    clip_far_to_zero: bool = True,
) -> np.ndarray:
    """Encode metric depth map (meters, float32) to standard 16-bit millimeter PNG array.

    Convention: ``uint16 = round(depth_m * 1000)``, ``0 = invalid / sky / out-of-range``.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    out = np.zeros(d.shape, dtype=np.uint16)
    valid = np.isfinite(d) & (d >= float(min_depth_m))
    if clip_far_to_zero:
        valid &= d <= float(max_depth_m)
        if np.any(valid):
            mm = np.rint(d[valid] * 1000.0)
            out[valid] = np.clip(mm, 1.0, 65535.0).astype(np.uint16)
    else:
        if np.any(valid):
            mm = np.rint(np.minimum(d[valid], float(max_depth_m)) * 1000.0)
            out[valid] = np.clip(mm, 1.0, 65535.0).astype(np.uint16)
    return out


def uint16_mm_to_depth(depth_u16: np.ndarray) -> np.ndarray:
    """Decode 16-bit millimeter depth map back to float32 meters (0 -> 0.0)."""
    return np.asarray(depth_u16, dtype=np.float32) * 0.001


def save_depth_png16(
    path: PathLike,
    depth_m: np.ndarray,
    min_depth_m: float = 0.1,
    max_depth_m: float = 65.535,
    clip_far_to_zero: bool = True,
    compression_level: int = 3,
) -> Path:
    """Save metric depth map (meters) as lossless 16-bit millimeter PNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    u16 = depth_to_uint16_mm(
        depth_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        clip_far_to_zero=clip_far_to_zero,
    )
    ok = cv2.imwrite(str(p), u16, [cv2.IMWRITE_PNG_COMPRESSION, int(compression_level)])
    if not ok:
        raise IOError(f"Failed to write 16-bit PNG depth map: {p}")
    return p


def load_depth_png16(path: PathLike) -> np.ndarray:
    """Load lossless 16-bit millimeter PNG depth map as float32 meters (0 = invalid)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read depth PNG: {path}")
    if raw.dtype != np.uint16:
        raise ValueError(f"Expected uint16 depth PNG at {path}, got {raw.dtype}")
    return uint16_mm_to_depth(raw)
