"""SE(3)/SO(3) Lie-group utilities, camera models, and RELLIS-3D transform I/O.

Frame convention used throughout this package:
    ``T_dst_src`` (4x4 homogeneous matrix) maps a 3D point from ``src`` frame
    into ``dst`` frame:
        p_dst = R_dst_src @ p_src + t_dst_src

Important RELLIS-3D YAML conventions:
    * ``transforms.yaml`` key ``os1_cloud_node-pylon_camera_node`` stores
      ``T_os1_cam`` (camera -> Ouster). To project Ouster points into the
      camera frame, invert it: ``T_cam_os1 = invert_se3(T_os1_cam)``.
    * ``vel2os1.yaml`` key ``vel2os1`` stores ``T_os1_vel`` (Velodyne -> Ouster)
      directly (do NOT invert it; note ``utils/lidar2img.ipynb`` mistakenly
      calls ``get_mtx_from_yaml`` which inverts it and flips the Z offset sign).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# SO(3) / SE(3) Lie group helpers
# ---------------------------------------------------------------------------


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) using Rodrigues' formula."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    if theta < 1e-8:
        t2 = theta * theta
        return np.eye(3) + (1.0 - t2 / 6.0) * W + (0.5 - t2 / 24.0) * (W @ W)
    return (
        np.eye(3)
        + (np.sin(theta) / theta) * W
        + ((1.0 - np.cos(theta)) / (theta * theta)) * (W @ W)
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3) returning rotation vector (3,)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    return Rotation.from_matrix(R).as_rotvec()


def _left_jacobian_so3(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    return (
        np.eye(3)
        + ((1.0 - np.cos(theta)) / (theta * theta)) * W
        + ((theta - np.sin(theta)) / (theta ** 3)) * (W @ W)
    )


def _left_jacobian_inv_so3(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    if theta < 1e-8:
        return np.eye(3) - 0.5 * W + (1.0 / 12.0) * (W @ W)
    half = 0.5 * theta
    cot_half = np.cos(half) / np.sin(half)
    return (
        np.eye(3)
        - 0.5 * W
        + ((1.0 - half * cot_half) / (theta * theta)) * (W @ W)
    )


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map se(3) -> SE(3) with tangent vector xi = [rho(3), phi(3)]."""
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    rho = xi[:3]
    phi = xi[3:]
    R = so3_exp(phi)
    V = _left_jacobian_so3(phi)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithmic map SE(3) -> se(3) returning xi = [rho(3), phi(3)]."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    phi = so3_log(T[:3, :3])
    V_inv = _left_jacobian_inv_so3(phi)
    rho = V_inv @ T[:3, 3]
    return np.concatenate([rho, phi])


def make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct a 4x4 SE(3) matrix from 3x3 rotation R and 3-vector t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Nearest proper rotation matrix in Frobenius norm via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1
        R_proj = U @ Vt
    return R_proj


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a 4x4 rigid-body transform."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    Rt = T[:3, :3].T
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = Rt
    T_inv[:3, 3] = -Rt @ T[:3, 3]
    return T_inv


def perturb_left(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply left perturbation exp(delta) @ T where delta = [dt(3), dphi(3)]."""
    delta = np.asarray(delta, dtype=np.float64).reshape(6)
    return se3_exp(delta) @ np.asarray(T, dtype=np.float64)


def perturb_right(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply right perturbation T @ exp(delta) where delta = [dt(3), dphi(3)]."""
    delta = np.asarray(delta, dtype=np.float64).reshape(6)
    return np.asarray(T, dtype=np.float64) @ se3_exp(delta)


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform T to an (N, 3) point array."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) points, got {pts.shape}")
    return pts[:, :3] @ T[:3, :3].T + T[:3, 3]


def se3_from_quat_t(q_xyzw: Iterable[float], t_xyz: Iterable[float]) -> np.ndarray:
    """Build SE(3) from quaternion [x, y, z, w] and translation [x, y, z]."""
    q = np.asarray(list(q_xyzw), dtype=np.float64)
    q = q / np.linalg.norm(q)
    R = Rotation.from_quat(q).as_matrix()
    return make_se3(R, np.asarray(list(t_xyz), dtype=np.float64))


def quat_t_from_se3(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (q_xyzw, t_xyz) from a 4x4 SE(3) matrix."""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    q = Rotation.from_matrix(project_to_so3(T[:3, :3])).as_quat()
    return q, T[:3, 3].copy()


def se3_error(T_est: np.ndarray, T_ref: np.ndarray) -> Dict[str, object]:
    """Compute geodesic rotation error (deg) and translation error (m)."""
    T_est = np.asarray(T_est, dtype=np.float64)
    T_ref = np.asarray(T_ref, dtype=np.float64)
    R_diff = T_ref[:3, :3].T @ T_est[:3, :3]
    rot_vec = so3_log(R_diff)
    rot_err_deg = float(np.degrees(np.linalg.norm(rot_vec)))
    d_xyz = T_est[:3, 3] - T_ref[:3, 3]
    trans_err_m = float(np.linalg.norm(d_xyz))
    d_rpy_deg = Rotation.from_matrix(R_diff).as_euler("xyz", degrees=True)
    return {
        "rot_err_deg": rot_err_deg,
        "trans_err_m": trans_err_m,
        "d_rpy_deg": d_rpy_deg.tolist(),
        "d_xyz_m": d_xyz.tolist(),
    }


def se3_to_summary(T: np.ndarray) -> Dict[str, object]:
    """Human-readable dictionary summary of an SE(3) matrix."""
    q, t = quat_t_from_se3(T)
    rpy_deg = Rotation.from_quat(q).as_euler("xyz", degrees=True)
    return {
        "t_xyz_m": [round(float(v), 6) for v in t],
        "rpy_deg": [round(float(v), 4) for v in rpy_deg],
        "quat_xyzw": [round(float(v), 8) for v in q],
    }


# ---------------------------------------------------------------------------
# Camera & Stereo Models
# ---------------------------------------------------------------------------


# Confirmed Basler acA1920-50gc + 16mm lens distortion from raw checkerboard calibration (70 imgs, 0.26 px RMS)
DEFAULT_BASLER_DIST = np.array([-0.117836, -0.067137, 0.000503, -0.003076, 0.227134], dtype=np.float64)


@dataclass
class CameraModel:
    """Pinhole camera with 5-parameter Brown-Conrady (plumb_bob) distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 1920
    height: int = 1200
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    def __post_init__(self) -> None:
        self.fx = float(self.fx)
        self.fy = float(self.fy)
        self.cx = float(self.cx)
        self.cy = float(self.cy)
        self.width = int(self.width)
        self.height = int(self.height)
        d = np.asarray(self.dist, dtype=np.float64).ravel()
        if d.size < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[: d.size] = d
            d = padded
        self.dist = d[:5]

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def copy(self) -> "CameraModel":
        return CameraModel(
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            width=self.width,
            height=self.height,
            dist=self.dist.copy(),
        )

    def project(
        self,
        points_3d: np.ndarray,
        T_cam_src: Optional[np.ndarray] = None,
        min_depth: float = 0.2,
        margin: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points to distorted pixel coordinates.

        Returns:
            uv: (N, 2) pixel coordinates (NaN where depth <= min_depth)
            depth: (N,) camera Z coordinates
            valid: (N,) bool mask inside image bounds and depth > min_depth
        """
        pts = np.asarray(points_3d, dtype=np.float64)[:, :3]
        if T_cam_src is not None:
            pts = transform_points(T_cam_src, pts)

        z = pts[:, 2]
        front = z > min_depth
        uv = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
        if not np.any(front):
            return uv, z, np.zeros(pts.shape[0], dtype=bool)

        xn = pts[front, 0] / z[front]
        yn = pts[front, 1] / z[front]
        r2 = xn * xn + yn * yn
        k1, k2, p1, p2, k3 = self.dist
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn

        u = self.fx * xd + self.cx
        v = self.fy * yd + self.cy
        uv[front, 0] = u
        uv[front, 1] = v

        # Guard against radial distortion fold-back at extreme off-axis angles
        max_r2 = 4.0
        valid_front = (
            (r2 < max_r2)
            & (u >= margin)
            & (u < self.width - margin)
            & (v >= margin)
            & (v < self.height - margin)
        )
        valid = np.zeros(pts.shape[0], dtype=bool)
        valid[front] = valid_front
        return uv, z, valid

    @classmethod
    def from_camera_info_txt(
        cls,
        filepath: PathLike,
        width: int = 1920,
        height: int = 1200,
        dist: Optional[Iterable[float]] = None,
    ) -> "CameraModel":
        vals = np.loadtxt(str(filepath), dtype=np.float64).ravel()
        if vals.size < 4:
            raise ValueError(f"Expected >=4 intrinsics in {filepath}, got {vals.size}")
        d = DEFAULT_BASLER_DIST.copy() if dist is None else np.asarray(list(dist), dtype=np.float64)
        if vals.size >= 9 and dist is None:
            d = vals[4:9]
        return cls(fx=vals[0], fy=vals[1], cx=vals[2], cy=vals[3], width=width, height=height, dist=d)

    def to_camera_info_txt(self, filepath: PathLike) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"{self.fx:.6f} {self.fy:.6f} {self.cx:.6f} {self.cy:.6f}\n")

    @classmethod
    def from_yaml(cls, filepath: PathLike) -> "CameraModel":
        with open(filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if "camera_matrix" in data:
            K = np.asarray(data["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
            D = np.asarray(data["distortion_coefficients"]["data"], dtype=np.float64)
            w = int(data.get("image_width", 1920))
            h = int(data.get("image_height", 1200))
            return cls(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h, D)
        if "K" in data:
            K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
            D = np.asarray(data.get("D", np.zeros(5)), dtype=np.float64)
            w = int(data.get("width", 1920))
            h = int(data.get("height", 1200))
            return cls(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h, D)
        raise ValueError(f"Unrecognized camera YAML schema in {filepath}")

    def to_yaml(self, filepath: PathLike, camera_name: str = "pylon_camera_node") -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        K_list = self.K.ravel().tolist()
        P = np.zeros((3, 4), dtype=np.float64)
        P[:3, :3] = self.K
        payload = {
            "image_width": self.width,
            "image_height": self.height,
            "camera_name": camera_name,
            "camera_matrix": {"rows": 3, "cols": 3, "data": K_list},
            "distortion_model": "plumb_bob",
            "distortion_coefficients": {"rows": 1, "cols": 5, "data": self.dist.tolist()},
            "rectification_matrix": {"rows": 3, "cols": 3, "data": np.eye(3).ravel().tolist()},
            "projection_matrix": {"rows": 3, "cols": 4, "data": P.ravel().tolist()},
        }
        with open(filepath, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)


@dataclass
class StereoModel:
    """Stereo camera calibration matching RELLIS-3D ``nerian_camera_info.yaml``."""

    left: CameraModel
    right: CameraModel
    R: np.ndarray  # 3x3 rotation from left to right: p_right = R @ p_left + T
    T: np.ndarray  # 3x1 translation from left to right (meters)
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    reprojection_error: float = 0.0

    @property
    def T_right_left(self) -> np.ndarray:
        return make_se3(self.R, self.T)

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T))

    @classmethod
    def from_nerian_yaml(cls, filepath: PathLike) -> "StereoModel":
        with open(filepath, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        w, h = int(d["size"][0]), int(d["size"][1])
        M1 = np.asarray(d["M1"], dtype=np.float64).reshape(3, 3)
        M2 = np.asarray(d["M2"], dtype=np.float64).reshape(3, 3)
        D1 = np.asarray(d["D1"], dtype=np.float64).ravel()
        D2 = np.asarray(d["D2"], dtype=np.float64).ravel()
        left = CameraModel(M1[0, 0], M1[1, 1], M1[0, 2], M1[1, 2], w, h, D1)
        right = CameraModel(M2[0, 0], M2[1, 1], M2[0, 2], M2[1, 2], w, h, D2)
        return cls(
            left=left,
            right=right,
            R=np.asarray(d["R"], dtype=np.float64).reshape(3, 3),
            T=np.asarray(d["T"], dtype=np.float64).reshape(3),
            R1=np.asarray(d["R1"], dtype=np.float64).reshape(3, 3),
            R2=np.asarray(d["R2"], dtype=np.float64).reshape(3, 3),
            P1=np.asarray(d["P1"], dtype=np.float64).reshape(3, 4),
            P2=np.asarray(d["P2"], dtype=np.float64).reshape(3, 4),
            Q=np.asarray(d["Q"], dtype=np.float64).reshape(4, 4),
            reprojection_error=float(d.get("reprojectionError", 0.0)),
        )

    def to_nerian_yaml(self, filepath: PathLike) -> None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "M1": self.left.K.ravel().tolist(),
            "D1": self.left.dist.ravel().tolist(),
            "M2": self.right.K.ravel().tolist(),
            "D2": self.right.dist.ravel().tolist(),
            "R1": self.R1.ravel().tolist(),
            "R2": self.R2.ravel().tolist(),
            "P1": self.P1.ravel().tolist(),
            "P2": self.P2.ravel().tolist(),
            "Q": self.Q.ravel().tolist(),
            "T": self.T.ravel().tolist(),
            "R": self.R.ravel().tolist(),
            "size": [self.left.width, self.left.height],
            "reprojectionError": float(self.reprojection_error),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)


# ---------------------------------------------------------------------------
# RELLIS-3D Transform YAML / KITTI Calib / Poses / URDF I/O
# ---------------------------------------------------------------------------


def load_yaml_transform(filepath: PathLike, key: str) -> np.ndarray:
    """Load raw 4x4 transform from RELLIS YAML ({key: {q: {x,y,z,w}, t: {x,y,z}}})."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if key not in data:
        raise KeyError(f"Key '{key}' not found in {filepath} (keys={list(data.keys())})")
    entry = data[key]
    q = entry["q"]
    t = entry["t"]
    return se3_from_quat_t([q["x"], q["y"], q["z"], q["w"]], [t["x"], t["y"], t["z"]])


def save_yaml_transform(filepath: PathLike, key: str, T: np.ndarray) -> None:
    """Save a 4x4 SE(3) matrix in RELLIS-3D YAML schema."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    q, t = quat_t_from_se3(T)
    payload = {
        key: {
            "q": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])},
            "t": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
        }
    }
    with open(filepath, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def load_rellis_os1_to_cam(
    transforms_yaml_path: PathLike,
    key: str = "os1_cloud_node-pylon_camera_node",
) -> np.ndarray:
    """Load ``T_cam_os1`` (maps Ouster points into Basler camera optical frame).

    ``transforms.yaml`` stores ``T_os1_cam`` (camera in Ouster frame), so we invert it.
    """
    T_os1_cam = load_yaml_transform(transforms_yaml_path, key)
    return invert_se3(T_os1_cam)


def save_rellis_os1_to_cam(
    transforms_yaml_path: PathLike,
    T_cam_os1: np.ndarray,
    key: str = "os1_cloud_node-pylon_camera_node",
) -> None:
    """Save ``T_cam_os1`` in RELLIS-3D ``transforms.yaml`` convention (``T_os1_cam``)."""
    save_yaml_transform(transforms_yaml_path, key, invert_se3(T_cam_os1))


def load_rellis_vel_to_os1(
    vel2os1_yaml_path: PathLike,
    key: str = "vel2os1",
) -> np.ndarray:
    """Load ``T_os1_vel`` (maps Velodyne points directly into Ouster LiDAR frame).

    Note: ``vel2os1.yaml`` already stores ``T_os1_vel`` (e.g. t_z = -0.092 m because
    Ouster is mounted ~9.2 cm above Velodyne). Do NOT invert it.
    """
    return load_yaml_transform(vel2os1_yaml_path, key)


def save_rellis_vel_to_os1(
    vel2os1_yaml_path: PathLike,
    T_os1_vel: np.ndarray,
    key: str = "vel2os1",
) -> None:
    """Save ``T_os1_vel`` in RELLIS-3D ``vel2os1.yaml`` convention."""
    save_yaml_transform(vel2os1_yaml_path, key, T_os1_vel)


def load_kitti_calib(calib_txt_path: PathLike) -> Dict[str, np.ndarray]:
    """Parse KITTI-format calib.txt (P0..P3, Tr / Tr_velo_to_cam)."""
    result: Dict[str, np.ndarray] = {}
    with open(calib_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val_str = line.split(":", 1)
            vals = np.fromstring(val_str.strip(), sep=" ", dtype=np.float64)
            if vals.size == 12:
                mat = vals.reshape(3, 4)
                if key.strip().startswith("Tr"):
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :] = mat
                    result[key.strip()] = T
                else:
                    result[key.strip()] = mat
            elif vals.size == 9:
                result[key.strip()] = vals.reshape(3, 3)
    return result


def save_kitti_calib(
    calib_txt_path: PathLike,
    T_cam_lidar: np.ndarray,
    camera: Optional[CameraModel] = None,
) -> None:
    """Write KITTI-format calib.txt with P0..P3 and Tr."""
    Path(calib_txt_path).parent.mkdir(parents=True, exist_ok=True)
    P = np.zeros((3, 4), dtype=np.float64)
    if camera is not None:
        P[:3, :3] = camera.K
    else:
        P[:3, :3] = np.eye(3)

    def _fmt(arr: np.ndarray) -> str:
        return " ".join(f"{v:.12e}" for v in arr.ravel())

    with open(calib_txt_path, "w", encoding="utf-8") as f:
        for i in range(4):
            f.write(f"P{i}: {_fmt(P)}\n")
        f.write(f"Tr: {_fmt(T_cam_lidar[:3, :])}\n")


def load_poses_txt(poses_txt_path: PathLike) -> np.ndarray:
    """Load RELLIS-3D/SemanticKITTI poses.txt (each row is 12 floats of 3x4 T_world_sensor)."""
    rows: List[np.ndarray] = []
    with open(poses_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = np.fromstring(line, sep=" ", dtype=np.float64)
            if vals.size == 12:
                T = np.eye(4, dtype=np.float64)
                T[:3, :] = vals.reshape(3, 4)
                rows.append(T)
    if not rows:
        return np.zeros((0, 4, 4), dtype=np.float64)
    return np.stack(rows, axis=0)


def export_urdf_sensor_snippet(
    parent_to_child: Dict[Tuple[str, str], np.ndarray],
) -> str:
    """Generate URDF fixed <joint> XML blocks for calibrated sensor extrinsics.

    Each key is ``(parent_link, child_link)`` and value is ``T_parent_child``.
    """
    lines = ["<!-- Calibrated RELLIS-3D Sensor Extrinsics -->"]
    for (parent, child), T in parent_to_child.items():
        xyz = T[:3, 3]
        rpy = Rotation.from_matrix(project_to_so3(T[:3, :3])).as_euler("xyz", degrees=False)
        jname = f"{parent}_to_{child}".replace("/", "_")
        lines.extend(
            [
                f'<link name="{child}" />',
                f'<joint name="{jname}" type="fixed">',
                f'  <parent link="{parent}" />',
                f'  <child link="{child}" />',
                f'  <origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" '
                f'rpy="{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}" />',
                "</joint>",
            ]
        )
    return "\n".join(lines) + "\n"
