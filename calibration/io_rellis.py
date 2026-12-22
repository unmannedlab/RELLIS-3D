"""Unified RELLIS-3D dataset loaders (sequences, utils/example, extracted bags, IMU CSVs)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from .geometry import CameraModel, load_kitti_calib, load_poses_txt


PathLike = Union[str, Path]


@dataclass
class RellisFrame:
    """One synchronized multi-sensor observation from RELLIS-3D."""

    frame_id: str
    timestamp: Optional[float] = None
    os1_points: Optional[np.ndarray] = None  # (N, 4) float32 [x, y, z, intensity]
    vel_points: Optional[np.ndarray] = None  # (M, 4) float32 [x, y, z, intensity]
    os1_labels: Optional[np.ndarray] = None  # (N,) uint32 semantic IDs
    image: Optional[np.ndarray] = None  # (H, W, 3) BGR uint8
    image_labels: Optional[np.ndarray] = None  # (H, W) uint8/uint16 semantic IDs
    nerian_left: Optional[np.ndarray] = None  # (H, W) or (H, W, 3) uint8
    nerian_right: Optional[np.ndarray] = None  # (H, W) or (H, W, 3) uint8
    pose: Optional[np.ndarray] = None  # (4, 4) float64 T_world_os1


@dataclass
class ImuStream:
    """Time-stamped IMU measurements."""

    timestamps: np.ndarray  # (N,) seconds
    gyro: np.ndarray  # (N, 3) rad/s
    accel: np.ndarray  # (N, 3) m/s^2
    quat_xyzw: Optional[np.ndarray] = None  # (N, 4) optional orientation


def load_kitti_bin(filepath: PathLike, min_range: float = 0.0) -> np.ndarray:
    """Load KITTI-format .bin point cloud -> (N, 4) float32 [x, y, z, intensity]."""
    pts = np.fromfile(str(filepath), dtype=np.float32).reshape(-1, 4)
    if min_range > 0.0:
        r2 = np.sum(pts[:, :3] ** 2, axis=1)
        pts = pts[r2 >= min_range * min_range]
    return pts


def load_semantickitti_label(filepath: PathLike) -> np.ndarray:
    """Load SemanticKITTI .label file -> (N,) uint32 semantic class IDs."""
    raw = np.fromfile(str(filepath), dtype=np.uint32)
    return raw & 0xFFFF


def _extract_frame_num(name: str) -> Optional[int]:
    m = re.search(r"frame(\d+)", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", name)
    if m:
        return int(m.group(1))
    return None


def _extract_timestamp_from_name(name: str) -> Optional[float]:
    m = re.search(r"-(\d{10})_(\d{3})", name)
    if m:
        return float(m.group(1)) + float(m.group(2)) * 1e-3
    return None


def load_example_frame(example_dir: PathLike) -> RellisFrame:
    """Load the bundled single-frame example in ``utils/example/``."""
    d = Path(example_dir)
    os1_bin = d / "000104.bin"
    vel_bin = d / "vel000104.bin"
    os1_lbl = d / "000104.label"
    img_jpg = d / "frame000104-1581624663_149.jpg"
    img_lbl = d / "frame000104-1581624663_149.png"

    return RellisFrame(
        frame_id="000104",
        timestamp=_extract_timestamp_from_name(img_jpg.name),
        os1_points=load_kitti_bin(os1_bin) if os1_bin.exists() else None,
        vel_points=load_kitti_bin(vel_bin) if vel_bin.exists() else None,
        os1_labels=load_semantickitti_label(os1_lbl) if os1_lbl.exists() else None,
        image=cv2.imread(str(img_jpg), cv2.IMREAD_COLOR) if img_jpg.exists() else None,
        image_labels=cv2.imread(str(img_lbl), cv2.IMREAD_UNCHANGED) if img_lbl.exists() else None,
    )


def _index_files_by_frame(directory: Path, exts: Tuple[str, ...]) -> Dict[int, Path]:
    if not directory.exists():
        return {}
    out: Dict[int, Path] = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            fnum = _extract_frame_num(p.stem)
            if fnum is not None:
                out[fnum] = p
    return out


def load_rellis_sequence(
    seq_dir: PathLike,
    max_frames: Optional[int] = None,
    stride: int = 1,
    require_image: bool = False,
    require_velodyne: bool = False,
) -> Tuple[List[RellisFrame], Dict[str, object]]:
    """Load frames from a RELLIS-3D sequence directory, extracted bag dir, or ``utils/example``.

    Returns:
        frames: list of ``RellisFrame``
        meta: dict with optional keys ``calib``, ``poses``, ``camera``, ``layout``
    """
    root = Path(seq_dir)
    meta: Dict[str, object] = {}

    # Case 1: utils/example single-frame directory
    if (root / "000104.bin").exists() and (root / "frame000104-1581624663_149.jpg").exists():
        meta["layout"] = "example"
        if (root / "camera_info.txt").exists():
            meta["camera"] = CameraModel.from_camera_info_txt(root / "camera_info.txt")
        return [load_example_frame(root)], meta

    # Case 2: Extracted ROS bag directory (has meta/manifest.yaml)
    manifest_path = root / "meta" / "manifest.yaml"
    if manifest_path.exists():
        meta["layout"] = "extracted_bag"
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = yaml.safe_load(f)
        entries = manifest.get("frames", [])[:: max(1, stride)]
        if max_frames is not None:
            entries = entries[:max_frames]
        frames: List[RellisFrame] = []
        for e in entries:
            fr = RellisFrame(
                frame_id=str(e["frame_id"]),
                timestamp=e.get("timestamp"),
                os1_points=load_kitti_bin(root / e["os1_bin"]) if "os1_bin" in e else None,
                vel_points=load_kitti_bin(root / e["vel_bin"]) if "vel_bin" in e else None,
                image=cv2.imread(str(root / e["pylon_img"]), cv2.IMREAD_COLOR)
                if "pylon_img" in e
                else None,
                nerian_left=cv2.imread(str(root / e["nerian_left"]), cv2.IMREAD_UNCHANGED)
                if "nerian_left" in e
                else None,
                nerian_right=cv2.imread(str(root / e["nerian_right"]), cv2.IMREAD_UNCHANGED)
                if "nerian_right" in e
                else None,
            )
            if require_image and fr.image is None:
                continue
            if require_velodyne and fr.vel_points is None:
                continue
            frames.append(fr)
        return frames, meta

    # Case 3: Standard RELLIS-3D sequence (e.g., Rellis-3D/00000)
    meta["layout"] = "rellis_sequence"
    os1_map = _index_files_by_frame(root / "os1_cloud_node_kitti_bin", (".bin",))
    vel_map = _index_files_by_frame(root / "vel_cloud_node_kitti_bin", (".bin",))
    os1_lbl_map = _index_files_by_frame(root / "os1_cloud_node_semantickitti_label_id", (".label",))
    img_map = _index_files_by_frame(root / "pylon_camera_node", (".jpg", ".jpeg", ".png"))
    img_lbl_map = _index_files_by_frame(root / "pylon_camera_node_label_id", (".png",))
    nl_map = _index_files_by_frame(root / "nerian_left", (".png", ".jpg"))
    nr_map = _index_files_by_frame(root / "nerian_right", (".png", ".jpg"))

    poses = load_poses_txt(root / "poses.txt") if (root / "poses.txt").exists() else None
    if poses is not None:
        meta["poses"] = poses
    if (root / "calib.txt").exists():
        meta["calib"] = load_kitti_calib(root / "calib.txt")
    if (root / "camera_info.txt").exists():
        meta["camera"] = CameraModel.from_camera_info_txt(root / "camera_info.txt")

    all_ids = sorted(set(os1_map) | set(img_map) | set(vel_map))
    selected: List[int] = []
    for fid in all_ids:
        if require_image and fid not in img_map:
            continue
        if require_velodyne and fid not in vel_map:
            continue
        selected.append(fid)

    selected = selected[:: max(1, stride)]
    if max_frames is not None:
        selected = selected[:max_frames]

    frames = []
    for fid in selected:
        pose = poses[fid] if (poses is not None and fid < len(poses)) else None
        img_path = img_map.get(fid)
        ts = _extract_timestamp_from_name(img_path.name) if img_path is not None else None
        frames.append(
            RellisFrame(
                frame_id=f"{fid:06d}",
                timestamp=ts,
                os1_points=load_kitti_bin(os1_map[fid]) if fid in os1_map else None,
                vel_points=load_kitti_bin(vel_map[fid]) if fid in vel_map else None,
                os1_labels=load_semantickitti_label(os1_lbl_map[fid]) if fid in os1_lbl_map else None,
                image=cv2.imread(str(img_path), cv2.IMREAD_COLOR) if img_path is not None else None,
                image_labels=cv2.imread(str(img_lbl_map[fid]), cv2.IMREAD_UNCHANGED)
                if fid in img_lbl_map
                else None,
                nerian_left=cv2.imread(str(nl_map[fid]), cv2.IMREAD_UNCHANGED) if fid in nl_map else None,
                nerian_right=cv2.imread(str(nr_map[fid]), cv2.IMREAD_UNCHANGED) if fid in nr_map else None,
                pose=pose,
            )
        )
    return frames, meta


def load_imu_csv(filepath: PathLike) -> ImuStream:
    """Load IMU stream from CSV with columns: timestamp,wx,wy,wz,ax,ay,az[,qx,qy,qz,qw]."""
    ts_list, gyro_list, accel_list, quat_list = [], [], [], []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts_list.append(float(row["timestamp"]))
            gyro_list.append([float(row["wx"]), float(row["wy"]), float(row["wz"])])
            accel_list.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
            if all(k in row and row[k] != "" for k in ("qx", "qy", "qz", "qw")):
                quat_list.append(
                    [float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])]
                )
    return ImuStream(
        timestamps=np.asarray(ts_list, dtype=np.float64),
        gyro=np.asarray(gyro_list, dtype=np.float64),
        accel=np.asarray(accel_list, dtype=np.float64),
        quat_xyzw=np.asarray(quat_list, dtype=np.float64) if len(quat_list) == len(ts_list) else None,
    )
