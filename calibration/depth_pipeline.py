"""Production multi-GPU stereo depth & LiDAR-stereo fusion generation pipeline for RELLIS-3D.

Extracts hardware-timestamp-synchronized Nerian Karmin2 stereo pairs and Ouster OS1-64
scans from RELLIS-3D ROS 1 bags and exports standard 16-bit PNG millimeter depth maps
(``uint16 = round(depth_m * 1000)``, ``0 = invalid``):

    * ``nerian_left/`` & ``nerian_right/``  : rectified 800x592 stereo pairs
    * ``stereo_depth_pure/``                : 800x592 pure neural stereo depth (zero per-frame
                                              LiDAR leakage, with static rig affine calibration)
    * ``depth_fused_os1_stereo/``           : 800x592 full Ouster OS1-64 + neural stereo
                                              Screened Poisson fused dense metric depth
    * ``pylon_camera_node_depth/``          : 1920x1200 Basler-aligned dense RGB-D depth
                                              aligned pixel-for-pixel with RELLIS-3D Basler RGB
                                              images and 2D semantic labels

With the scan poses of a sequence (``poses_txt`` / ``pose_times_txt``) the sensor clock offsets
of the calibration file are applied and the motion of the vehicle between the Ouster sweep,
the stereo exposure and the Basler exposure is removed (see ``calibration/motion.py``); the
``2026-12-24c`` depth maps were rendered this way.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import dataclasses
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import cv2
import numpy as np
import yaml

from .geometry import CameraModel, PathLike, StereoModel, invert_se3
from .motion import OS1_GYRO_BIAS_RAD_S, SequenceMotion
from .rosbag_reader import iter_synced_stereo_frames, read_gyro_and_camera_stamps
from .stereo_fusion import (
    ONNXStereoBackend,
    SGBMStereoBackend,
    StereoRectifier,
    apply_static_disparity_affine,
    evaluate_disparity_against_gt,
    fit_static_rig_affine,
    fuse_screened_poisson,
    project_depth_to_basler,
    resolve_stereo_model,
    save_depth_png16,
)

ALL_PRODUCTS = ("rectified", "pure", "fused", "basler")

_FRAME_TS_RE = re.compile(r"-(\d{10})_(\d{3})(?:\.[^.]+)?$")


def parse_timestamp_from_stem(stem: str) -> Optional[float]:
    """Parse Unix timestamp (seconds) from RELLIS-3D filename like ``frame000364-1581624689_150``."""
    m = _FRAME_TS_RE.search(stem)
    if not m:
        return None
    return float(m.group(1)) + float(m.group(2)) * 1e-3


def collect_target_frames_from_dir(directory: PathLike) -> List[Tuple[str, float]]:
    """Collect unique ``[(stem, timestamp_sec), ...]`` from a RELLIS-3D image/label directory."""
    root = Path(directory)
    exts = {".png", ".jpg", ".jpeg"}
    seen = set()
    items: List[Tuple[str, float]] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if p.stem in seen:
            continue
        ts = parse_timestamp_from_stem(p.stem)
        if ts is not None:
            seen.add(p.stem)
            items.append((p.stem, ts))
    items.sort(key=lambda x: x[1])
    return items


def collect_target_frames_from_list(
    list_path: PathLike, sequence: Optional[str] = None
) -> List[Tuple[str, float]]:
    """Collect ``[(stem, timestamp_sec), ...]`` from a RELLIS-3D split ``.lst`` or text file."""
    items: List[Tuple[str, float]] = []
    seen = set()
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip().split()
            if not tok:
                continue
            rel = tok[0]
            if sequence is not None:
                parts = Path(rel).parts
                if sequence not in parts:
                    continue
            stem = Path(rel).stem
            if stem in seen:
                continue
            ts = parse_timestamp_from_stem(stem)
            if ts is not None:
                seen.add(stem)
                items.append((stem, ts))
    items.sort(key=lambda x: x[1])
    return items


@dataclass
class DepthCalibration:
    stereo: StereoModel
    rectifier: StereoRectifier
    basler_cam: CameraModel
    T_left_os1: np.ndarray
    T_pylon_left: np.ndarray
    T_pylon_os1: np.ndarray
    version: Optional[str] = None
    # sequence whose own transforms were used; None = the transforms common to all sequences
    sequence: Optional[str] = None


def bundle_sequence_key(
    bundle: Dict[str, Any], seq_name: Optional[str], bag_path: Optional[PathLike] = None
) -> Optional[str]:
    """Key of ``transforms_T_anchor_sensor_by_sequence`` for a sequence name or a bag file.

    Calibration files from ``2026-12-24c`` on hold one Basler transform per sequence. The key is
    the sequence ID (``00000``); when the ID is not known, the bag file name is looked up in
    ``camera_update.sequence_bags``. Returns ``None`` if the file has no entry for the sequence.
    """
    per_seq = bundle.get("transforms_T_anchor_sensor_by_sequence") or {}
    if not per_seq:
        return None
    if seq_name is not None and str(seq_name) in per_seq:
        return str(seq_name)
    bags = (bundle.get("camera_update") or {}).get("sequence_bags") or {}
    names = {str(seq_name)} if seq_name else set()
    if bag_path is not None:
        names.add(Path(bag_path).stem)
    for key, bag_name in bags.items():
        if str(bag_name) in names and str(key) in per_seq:
            return str(key)
    return None


def static_affine_from_bundle(
    bundle_yaml: PathLike, model_name: str
) -> Optional[Tuple[float, float]]:
    """Static rig disparity constants ``(scale, bias_px)`` stored in a calibration file.

    They belong to one stereo model; ``None`` if the file has none for ``model_name``.
    """
    bundle = yaml.safe_load(Path(bundle_yaml).read_text(encoding="utf-8"))
    aff = (bundle.get("stereo") or {}).get("static_rig_disparity_affine")
    if not aff or str(aff.get("model", "")).lower() != str(model_name).lower():
        return None
    return float(aff["scale"]), float(aff["bias_px"])


def load_depth_calibration(
    nerian_yaml: PathLike,
    bundle_yaml: PathLike,
    pylon_yaml: Optional[PathLike] = None,
    sequence: Optional[str] = None,
) -> DepthCalibration:
    """Load confirmed Nerian stereo, Basler RGB, and multi-sensor SE(3) extrinsics.

    ``pylon_yaml`` may be left out when the calibration file carries the Basler lens
    (``cameras.pylon_camera``, files of ``2026-12-24`` and later). ``sequence`` selects the
    transforms of that sequence where the file holds them per sequence (``2026-12-24c``: the
    Basler rotation); without it the transform common to all sequences is used.
    """
    stereo = StereoModel.from_nerian_yaml(nerian_yaml)
    rectifier = StereoRectifier(stereo)
    bundle = yaml.safe_load(Path(bundle_yaml).read_text(encoding="utf-8"))

    if pylon_yaml is None:
        cam = (bundle.get("cameras") or {}).get("pylon_camera")
        if cam is None:
            raise ValueError(
                f"{bundle_yaml} has no cameras.pylon_camera block: pass the Basler camera_info file"
            )
        K = np.array(cam["K"], dtype=np.float64).reshape(3, 3)
        basler_cam = CameraModel(
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            width=int(cam["width"]),
            height=int(cam["height"]),
            dist=np.array(cam["dist"], dtype=np.float64),
        )
    elif Path(pylon_yaml).suffix.lower() in (".yaml", ".yml"):
        d = yaml.safe_load(Path(pylon_yaml).read_text(encoding="utf-8"))
        K = np.array(d["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
        dist = np.array(d["distortion_coefficients"]["data"], dtype=np.float64)
        basler_cam = CameraModel(
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            width=int(d["image_width"]),
            height=int(d["image_height"]),
            dist=dist,
        )
    else:
        basler_cam = CameraModel.from_camera_info_txt(Path(pylon_yaml))

    tfs = dict(bundle["transforms_T_anchor_sensor"])
    per_seq = bundle.get("transforms_T_anchor_sensor_by_sequence") or {}
    seq_key = sequence if sequence is not None and str(sequence) in per_seq else None
    if seq_key is not None:
        tfs.update(per_seq[str(seq_key)])
    elif per_seq:
        warnings.warn(
            f"{bundle_yaml} holds transforms per sequence ({', '.join(sorted(per_seq))}) and "
            f"sequence {sequence!r} is not among them: using the transform common to all "
            "sequences, which is a few pixels off in the Basler image.",
            stacklevel=2,
        )
    T_os1_left = np.array(tfs["nerian_left"], dtype=np.float64)
    T_os1_pylon = np.array(tfs["pylon_camera"], dtype=np.float64)
    T_left_os1 = invert_se3(T_os1_left)
    T_pylon_os1 = invert_se3(T_os1_pylon)
    T_pylon_left = T_pylon_os1 @ T_os1_left

    return DepthCalibration(
        stereo=stereo,
        rectifier=rectifier,
        basler_cam=basler_cam,
        T_left_os1=T_left_os1,
        T_pylon_left=T_pylon_left,
        T_pylon_os1=T_pylon_os1,
        version=None if bundle.get("version") is None else str(bundle["version"]),
        sequence=None if seq_key is None else str(seq_key),
    )


def build_sequence_motion(
    bag_path: PathLike,
    bundle_yaml: PathLike,
    poses_txt: PathLike,
    pose_times_txt: PathLike,
    sequence: Optional[str] = None,
    target_frames: Optional[Sequence[Tuple[str, float]]] = None,
    gyro_bias: Optional[Sequence[float]] = OS1_GYRO_BIAS_RAD_S,
    pad_sec: float = 1.0,
) -> SequenceMotion:
    """Motion model of one sequence: scan poses, plus Ouster gyro and Basler stamps from the bag.

    With ``target_frames`` only the parts of the bag around those frames are read.
    """
    windows = None
    if target_frames is not None:
        windows = [(float(ts) - pad_sec, float(ts) + pad_sec) for _, ts in target_frames]
    aux = read_gyro_and_camera_stamps(bag_path, time_windows=windows)
    if aux["gyro_times"].shape[0] < 2:
        warnings.warn(
            f"{bag_path}: no Ouster IMU messages found, the rotation between scan poses is "
            "interpolated without the gyro.",
            stacklevel=2,
        )
    return SequenceMotion.from_files(
        bundle_yaml,
        poses_txt,
        pose_times_txt,
        sequence=sequence,
        gyro_times=aux["gyro_times"],
        gyro_imu=aux["gyro"],
        basler_stamps=aux["camera_stamps"],
        gyro_bias=gyro_bias,
    )


def _frame_already_done(out_seq: Path, stem: str, products: Sequence[str]) -> bool:
    checks: List[Path] = []
    if "rectified" in products:
        checks.append(out_seq / "nerian_left" / f"{stem}.png")
        checks.append(out_seq / "nerian_right" / f"{stem}.png")
    if "pure" in products:
        checks.append(out_seq / "stereo_depth_pure" / f"{stem}.png")
    if "fused" in products:
        checks.append(out_seq / "depth_fused_os1_stereo" / f"{stem}.png")
    if "basler" in products:
        checks.append(out_seq / "pylon_camera_node_depth" / f"{stem}.png")
    return bool(checks) and all(p.exists() and p.stat().st_size > 0 for p in checks)


def process_and_export_frame(
    stem: str,
    rect_l: np.ndarray,
    rect_r: np.ndarray,
    disp_raw: np.ndarray,
    os1_points: Optional[np.ndarray],
    calib: DepthCalibration,
    out_seq: Path,
    products: Sequence[str] = ALL_PRODUCTS,
    static_affine: Optional[Tuple[float, float]] = None,
    min_disp: float = 0.5,
    min_depth_m: float = 0.5,
    max_depth_m: float = 65.5,
    poisson_downsample: int = 2,
    png_compression: int = 3,
    sync_meta: Optional[Dict[str, Any]] = None,
    infer_ms: float = 0.0,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Post-process one neural stereo disparity prediction and export requested PNG products.

    ``os1_points`` are taken as given: with motion correction they are already in the Ouster
    frame at the stereo exposure and ``calib.T_pylon_left`` is the transform of this frame.
    ``extra_meta`` is appended to the frame record.
    """
    rect = calib.rectifier
    prod_set = set(products)
    record: Dict[str, Any] = {
        "stem": stem,
        "infer_ms": round(float(infer_ms), 2),
    }
    if sync_meta:
        record.update(sync_meta)

    # 1. Rectified stereo pairs
    if "rectified" in prod_set:
        cv2.imwrite(
            str(out_seq / "nerian_left" / f"{stem}.png"),
            rect_l,
            [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
        )
        cv2.imwrite(
            str(out_seq / "nerian_right" / f"{stem}.png"),
            rect_r,
            [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
        )

    # 2. Pure neural stereo depth (zero per-frame LiDAR leakage)
    if static_affine is not None:
        disp_pure = apply_static_disparity_affine(
            disp_raw, scale=static_affine[0], bias_px=static_affine[1], min_disp=min_disp
        )
    else:
        disp_pure = disp_raw
    depth_pure = rect.disparity_to_depth(disp_pure, min_disp=min_disp, max_depth=max_depth_m)
    record["pure_valid_pct"] = round(float(100.0 * np.mean(depth_pure >= min_depth_m)), 2)

    if "pure" in prod_set:
        save_depth_png16(
            out_seq / "stereo_depth_pure" / f"{stem}.png",
            depth_pure,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            compression_level=png_compression,
        )

    # 3. Full Ouster OS1-64 + neural stereo Screened Poisson fused depth
    depth_for_basler = depth_pure
    need_fusion = ("fused" in prod_set) or ("basler" in prod_set)
    if need_fusion and os1_points is not None and os1_points.shape[0] > 0:
        os1_proj = rect.project_lidar_to_rect(
            os1_points, calib.T_left_os1, min_depth=1.5, max_depth=max_depth_m
        )
        disp_fused, fstats = fuse_screened_poisson(
            disp_raw,
            os1_proj["disp_map"],
            rect_l,
            downsample=poisson_downsample,
            min_disp=min_disp,
        )
        depth_fused = rect.disparity_to_depth(disp_fused, min_disp=min_disp, max_depth=max_depth_m)
        depth_for_basler = depth_fused
        record["fusion_ms"] = round(float(fstats.runtime_ms), 2)
        record["fusion_affine_scale"] = round(float(fstats.affine_scale), 4)
        record["fusion_affine_bias_px"] = round(float(fstats.affine_bias_px), 3)
        record["os1_lidar_raw"] = int(fstats.n_lidar_raw)
        record["os1_lidar_inliers"] = int(fstats.n_lidar_inliers)
        record["fused_valid_pct"] = round(float(100.0 * np.mean(depth_fused >= min_depth_m)), 2)

        # Quick pure-stereo vs Ouster agreement metric (zero-leakage monitoring)
        ev_pure = evaluate_disparity_against_gt(disp_pure, os1_proj, rect.fB, max_eval_depth=40.0)
        if ev_pure.get("overall", {}).get("n", 0) > 0:
            record["pure_vs_os1_mae_m"] = ev_pure["overall"]["mae_m"]
            record["pure_vs_os1_med_m"] = ev_pure["overall"]["med_err_m"]
            record["pure_vs_os1_bias_px"] = ev_pure["overall"]["signed_disp_bias_px"]

        if "fused" in prod_set:
            save_depth_png16(
                out_seq / "depth_fused_os1_stereo" / f"{stem}.png",
                depth_fused,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                compression_level=png_compression,
            )
    elif "fused" in prod_set:
        # Fallback if Ouster scan was missing for this frame
        record["fused_fallback_pure"] = True
        save_depth_png16(
            out_seq / "depth_fused_os1_stereo" / f"{stem}.png",
            depth_pure,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            compression_level=png_compression,
        )

    # 4. Basler RGB-D projection (1920x1200)
    if "basler" in prod_set:
        t_b0 = time.perf_counter()
        depth_basler = project_depth_to_basler(
            depth_for_basler,
            rect,
            calib.T_pylon_left,
            calib.basler_cam,
            min_depth=max(min_depth_m, 1.0),
            max_depth=max_depth_m,
        )
        save_depth_png16(
            out_seq / "pylon_camera_node_depth" / f"{stem}.png",
            depth_basler,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            compression_level=png_compression,
        )
        record["basler_ms"] = round((time.perf_counter() - t_b0) * 1000.0, 2)
        record["basler_fill_pct"] = round(float(100.0 * np.mean(depth_basler >= min_depth_m)), 2)

    if extra_meta:
        record.update(extra_meta)
    return record


def _build_backend(
    model_name: str,
    model_path: Optional[str],
    scale_mode: str,
    input_size: Optional[Tuple[int, int]],
) -> Any:
    if model_name.lower() == "sgbm":
        return SGBMStereoBackend()
    spec = resolve_stereo_model(model_name, model_path=model_path)
    eff_scale = spec["scale_mode"] if scale_mode == "auto" else scale_mode
    eff_size = input_size if input_size is not None else spec.get("input_size")
    return ONNXStereoBackend(
        model_path=str(spec["model_path"]),
        model_type=str(spec["model_type"]),
        input_size=eff_size,
        scale_mode=str(eff_scale),
    )


def _gpu_shard_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Isolated worker process pinned to one GPU, reading a disjoint chunk slice of a bag."""
    gpu_id = cfg["gpu_id"]
    if gpu_id is not None and int(gpu_id) >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    t_start = time.perf_counter()
    calib = load_depth_calibration(
        cfg["nerian_yaml"], cfg["bundle_yaml"], cfg.get("pylon_yaml"), sequence=cfg.get("sequence")
    )
    backend = _build_backend(
        cfg["model_name"],
        cfg.get("model_path"),
        cfg.get("scale_mode", "auto"),
        cfg.get("input_size"),
    )

    out_seq = Path(cfg["out_seq"])
    products = tuple(cfg["products"])
    static_affine = tuple(cfg["static_affine"]) if cfg.get("static_affine") is not None else None
    resume = bool(cfg.get("resume", True))
    target_frames: Optional[List[Tuple[str, float]]] = cfg.get("target_frames")

    if target_frames is not None and resume:
        pending = [
            (s, ts) for s, ts in target_frames if not _frame_already_done(out_seq, s, products)
        ]
        skipped = len(target_frames) - len(pending)
    else:
        pending = target_frames
        skipped = 0

    if pending is not None and len(pending) == 0:
        return {
            "gpu_id": gpu_id,
            "worker_idx": cfg["worker_idx"],
            "processed": 0,
            "skipped": skipped,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "records": [],
            "calibration_version": calib.version,
            "calibration_sequence": calib.sequence,
            "motion_gyro": None,
        }

    cpu_workers = max(1, int(cfg.get("cpu_workers", 6)))
    max_pending_futures = cpu_workers * 2
    records: List[Dict[str, Any]] = []
    futures: List[Future] = []
    processed = 0
    tag = f"[seq={cfg['seq_name']} gpu={gpu_id} w={cfg['worker_idx']}]"
    need_os1 = ("fused" in products) or ("basler" in products)
    print(
        f"{tag} calibration {calib.version or Path(cfg['bundle_yaml']).name}, "
        + (
            f"transforms of sequence {calib.sequence}"
            if calib.sequence is not None
            else "transforms common to all sequences"
        ),
        flush=True,
    )

    motion: Optional[SequenceMotion] = None
    if cfg.get("poses_txt") and need_os1:
        t_m0 = time.perf_counter()
        motion = build_sequence_motion(
            cfg["bag_path"],
            cfg["bundle_yaml"],
            cfg["poses_txt"],
            cfg["pose_times_txt"],
            sequence=cfg.get("sequence"),
            target_frames=pending,
            gyro_bias=cfg.get("gyro_bias", OS1_GYRO_BIAS_RAD_S),
        )
        print(
            f"{tag} motion correction: {len(motion.traj.t)} scan poses, "
            f"gyro {'on' if motion.traj.has_gyro else 'off'}, "
            f"{len(motion.basler_stamps)} Basler stamps ({time.perf_counter() - t_m0:.1f}s)",
            flush=True,
        )

    def _drain_one() -> None:
        fut = futures.pop(0)
        records.append(fut.result())

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        frame_iter = iter_synced_stereo_frames(
            cfg["bag_path"],
            target_frames=pending,
            max_nerian_pair_dt=float(cfg.get("max_nerian_pair_dt", 0.005)),
            max_target_slop=float(cfg.get("max_target_slop", 0.08)),
            max_os1_slop=float(cfg.get("max_os1_slop", 0.10)),
            stride=int(cfg.get("stride", 1)),
            max_frames=cfg.get("max_frames"),
            include_os1=need_os1,
            os1_point_time=motion is not None,
        )
        for item in frame_iter:
            stem = item["stem"]
            if target_frames is None and resume and _frame_already_done(out_seq, stem, products):
                skipped += 1
                continue

            frame_calib = calib
            os1_points = item["os1_points"]
            motion_meta: Optional[Dict[str, Any]] = None
            if motion is not None:
                os1_points, T_pylon_left, motion_meta = motion.correct_frame(
                    item["target_ts"], item["nerian_ts"], item["os1_ts"], os1_points
                )
                frame_calib = dataclasses.replace(calib, T_pylon_left=T_pylon_left)

            rect_l, rect_r = calib.rectifier.rectify(item["img_left"], item["img_right"])
            disp_raw, infer_ms = backend.predict(rect_l, rect_r)
            sync_meta = {
                "target_ts": round(float(item["target_ts"]), 6),
                "nerian_ts": round(float(item["nerian_ts"]), 6),
                "dt_nerian_target_ms": round(float(item["dt_nerian_target"]) * 1000.0, 2),
                "dt_os1_nerian_ms": None
                if item["dt_os1_nerian"] is None
                else round(float(item["dt_os1_nerian"]) * 1000.0, 2),
            }
            fut = pool.submit(
                process_and_export_frame,
                stem=stem,
                rect_l=rect_l,
                rect_r=rect_r,
                disp_raw=disp_raw,
                os1_points=os1_points,
                calib=frame_calib,
                out_seq=out_seq,
                products=products,
                static_affine=static_affine,
                min_disp=float(cfg.get("min_disp", 0.5)),
                min_depth_m=float(cfg.get("min_depth_m", 0.5)),
                max_depth_m=float(cfg.get("max_depth_m", 65.5)),
                poisson_downsample=int(cfg.get("poisson_downsample", 2)),
                png_compression=int(cfg.get("png_compression", 3)),
                sync_meta=sync_meta,
                infer_ms=infer_ms,
                extra_meta=motion_meta,
            )
            futures.append(fut)
            processed += 1
            if len(futures) >= max_pending_futures:
                _drain_one()
            if processed % 100 == 0:
                elapsed = time.perf_counter() - t_start
                fps = processed / max(elapsed, 1e-6)
                tot_s = f"/{len(pending)}" if pending is not None else ""
                print(
                    f"{tag} {processed}{tot_s} frames ({fps:.2f} fps, infer={infer_ms:.1f}ms)",
                    flush=True,
                )

        while futures:
            _drain_one()

    elapsed = time.perf_counter() - t_start
    print(
        f"{tag} DONE: {processed} processed, {skipped} skipped in {elapsed:.1f}s "
        f"({processed / max(elapsed, 1e-6):.2f} fps)",
        flush=True,
    )
    return {
        "gpu_id": gpu_id,
        "worker_idx": cfg["worker_idx"],
        "processed": processed,
        "skipped": skipped,
        "elapsed_sec": round(elapsed, 2),
        "records": records,
        "calibration_version": calib.version,
        "calibration_sequence": calib.sequence,
        "motion_gyro": None if motion is None else bool(motion.traj.has_gyro),
    }


def _all_or_none(flags: Sequence[Optional[bool]]) -> Optional[bool]:
    """True if every worker that reported a flag reported True; None if none reported."""
    known = [bool(f) for f in flags if f is not None]
    return all(known) if known else None


def _summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"n_records": 0}

    def _mean(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in records if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _median(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in records if r.get(key) is not None]
        return round(float(np.median(vals)), 4) if vals else None

    def _abs_max(key: str) -> Optional[float]:
        vals = [abs(float(r[key])) for r in records if r.get(key) is not None]
        return round(float(np.max(vals)), 4) if vals else None

    return {
        "n_records": len(records),
        "mean_infer_ms": _mean("infer_ms"),
        "mean_fusion_ms": _mean("fusion_ms"),
        "mean_basler_ms": _mean("basler_ms"),
        "median_abs_dt_nerian_target_ms": round(
            float(np.median([abs(r["dt_nerian_target_ms"]) for r in records if r.get("dt_nerian_target_ms") is not None])),
            2,
        )
        if any(r.get("dt_nerian_target_ms") is not None for r in records)
        else None,
        "max_abs_dt_nerian_target_ms": _abs_max("dt_nerian_target_ms"),
        "median_abs_dt_os1_nerian_ms": round(
            float(np.median([abs(r["dt_os1_nerian_ms"]) for r in records if r.get("dt_os1_nerian_ms") is not None])),
            2,
        )
        if any(r.get("dt_os1_nerian_ms") is not None for r in records)
        else None,
        "max_abs_dt_os1_nerian_ms": _abs_max("dt_os1_nerian_ms"),
        "mean_pure_valid_pct": _mean("pure_valid_pct"),
        "mean_fused_valid_pct": _mean("fused_valid_pct"),
        "mean_basler_fill_pct": _mean("basler_fill_pct"),
        "mean_pure_vs_os1_mae_m": _mean("pure_vs_os1_mae_m"),
        "median_pure_vs_os1_med_m": _median("pure_vs_os1_med_m"),
        "median_pure_vs_os1_bias_px": _median("pure_vs_os1_bias_px"),
        "mean_fusion_affine_scale": _mean("fusion_affine_scale"),
        "mean_fusion_affine_bias_px": _mean("fusion_affine_bias_px"),
        "median_lidar_moved_cm": _median("lidar_moved_cm"),
        "median_rig_move_cm": _median("rig_move_cm"),
    }


def generate_depth_for_sequence(
    bag_path: PathLike,
    out_seq_dir: PathLike,
    nerian_yaml: PathLike,
    bundle_yaml: PathLike,
    pylon_yaml: Optional[PathLike],
    seq_name: str = "00000",
    model_name: str = "bridgedepth",
    model_path: Optional[PathLike] = None,
    scale_mode: str = "auto",
    input_size: Optional[Tuple[int, int]] = None,
    products: Sequence[str] = ALL_PRODUCTS,
    target_frames: Optional[Sequence[Tuple[str, float]]] = None,
    static_affine: Optional[Tuple[float, float]] = None,
    gpus: Sequence[int] = (0,),
    cpu_workers_per_gpu: int = 8,
    max_nerian_pair_dt: float = 0.005,
    max_target_slop: float = 0.08,
    max_os1_slop: float = 0.10,
    min_disp: float = 0.5,
    min_depth_m: float = 0.5,
    max_depth_m: float = 65.5,
    poisson_downsample: int = 2,
    png_compression: int = 3,
    stride: int = 1,
    max_frames: Optional[int] = None,
    resume: bool = True,
    poses_txt: Optional[PathLike] = None,
    pose_times_txt: Optional[PathLike] = None,
    gyro_bias: Optional[Sequence[float]] = OS1_GYRO_BIAS_RAD_S,
) -> Dict[str, Any]:
    """Generate RELLIS-3D stereo depth products for one sequence across 1+ GPUs.

    ``pylon_yaml=None`` takes the Basler lens from the calibration file. Where the calibration
    file holds transforms per sequence, those of ``seq_name`` are used (or of the sequence the
    bag belongs to). ``poses_txt`` with ``pose_times_txt`` (scan poses ``T_world_os1`` and their
    times, one row per scan) switches on the clock offsets and motion correction.
    """
    out_seq = Path(out_seq_dir)
    out_seq.mkdir(parents=True, exist_ok=True)
    prod_list = [p.strip().lower() for p in products]
    for p in prod_list:
        if p not in ALL_PRODUCTS:
            raise ValueError(f"Unknown product '{p}'. Choose from {ALL_PRODUCTS}")

    if "rectified" in prod_list:
        (out_seq / "nerian_left").mkdir(parents=True, exist_ok=True)
        (out_seq / "nerian_right").mkdir(parents=True, exist_ok=True)
    if "pure" in prod_list:
        (out_seq / "stereo_depth_pure").mkdir(parents=True, exist_ok=True)
    if "fused" in prod_list:
        (out_seq / "depth_fused_os1_stereo").mkdir(parents=True, exist_ok=True)
    if "basler" in prod_list:
        (out_seq / "pylon_camera_node_depth").mkdir(parents=True, exist_ok=True)

    if (poses_txt is None) != (pose_times_txt is None):
        raise ValueError("poses_txt and pose_times_txt must be given together")
    bundle = yaml.safe_load(Path(bundle_yaml).read_text(encoding="utf-8"))
    sequence = bundle_sequence_key(bundle, seq_name, bag_path)

    t0 = time.perf_counter()
    gpu_list = list(gpus) if gpus else [-1]
    targets_sorted: Optional[List[Tuple[str, float]]] = None
    if target_frames is not None:
        targets_sorted = sorted(
            [(str(s), float(ts)) for s, ts in target_frames], key=lambda x: x[1]
        )
        if max_frames is not None:
            targets_sorted = targets_sorted[: int(max_frames)]

    base_cfg: Dict[str, Any] = {
        "seq_name": seq_name,
        "bag_path": str(bag_path),
        "out_seq": str(out_seq),
        "nerian_yaml": str(nerian_yaml),
        "bundle_yaml": str(bundle_yaml),
        "pylon_yaml": None if pylon_yaml is None else str(pylon_yaml),
        "sequence": sequence,
        "poses_txt": None if poses_txt is None else str(poses_txt),
        "pose_times_txt": None if pose_times_txt is None else str(pose_times_txt),
        "gyro_bias": None if gyro_bias is None else [float(v) for v in gyro_bias],
        "model_name": model_name,
        "model_path": None if model_path is None else str(model_path),
        "scale_mode": scale_mode,
        "input_size": input_size,
        "products": prod_list,
        "static_affine": list(static_affine) if static_affine is not None else None,
        "cpu_workers": int(cpu_workers_per_gpu),
        "max_nerian_pair_dt": float(max_nerian_pair_dt),
        "max_target_slop": float(max_target_slop),
        "max_os1_slop": float(max_os1_slop),
        "min_disp": float(min_disp),
        "min_depth_m": float(min_depth_m),
        "max_depth_m": float(max_depth_m),
        "poisson_downsample": int(poisson_downsample),
        "png_compression": int(png_compression),
        "stride": int(stride),
        "max_frames": max_frames if targets_sorted is None else None,
        "resume": bool(resume),
    }

    worker_results: List[Dict[str, Any]] = []
    if len(gpu_list) > 1 and targets_sorted is not None and len(targets_sorted) >= len(gpu_list):
        # Contiguous timestamp sharding: zero duplicate chunk decompression across GPUs!
        n_w = len(gpu_list)
        shards: List[List[Tuple[str, float]]] = []
        n_tot = len(targets_sorted)
        for i in range(n_w):
            lo = (i * n_tot) // n_w
            hi = ((i + 1) * n_tot) // n_w
            shards.append(targets_sorted[lo:hi])

        ctx = mp.get_context("spawn")
        cfgs = []
        for idx, (gid, sh) in enumerate(zip(gpu_list, shards)):
            c = dict(base_cfg)
            c["gpu_id"] = gid
            c["worker_idx"] = idx
            c["target_frames"] = sh
            cfgs.append(c)
        with ctx.Pool(processes=n_w) as pool:
            worker_results = pool.map(_gpu_shard_worker, cfgs)
    else:
        c = dict(base_cfg)
        c["gpu_id"] = gpu_list[0]
        c["worker_idx"] = 0
        c["target_frames"] = targets_sorted
        if gpu_list[0] is not None and int(gpu_list[0]) >= 0 and model_name.lower() != "sgbm":
            # Run in a clean spawned subprocess so CUDA_VISIBLE_DEVICES takes effect cleanly
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=1) as pool:
                worker_results = pool.map(_gpu_shard_worker, [c])
        else:
            worker_results = [_gpu_shard_worker(c)]

    all_records: List[Dict[str, Any]] = []
    total_proc = 0
    total_skip = 0
    for wr in worker_results:
        total_proc += int(wr["processed"])
        total_skip += int(wr["skipped"])
        all_records.extend(wr["records"])
    all_records.sort(key=lambda r: r.get("target_ts", 0.0))

    elapsed = time.perf_counter() - t0
    summary = {
        "sequence": seq_name,
        "bag_path": str(bag_path),
        "model_name": model_name,
        "products": prod_list,
        "calibration": {
            "file": Path(bundle_yaml).name,
            "version": None if bundle.get("version") is None else str(bundle["version"]),
            "per_sequence_transforms_of": sequence,
            "basler_lens": "calibration file" if pylon_yaml is None else Path(pylon_yaml).name,
        },
        "motion_correction": None
        if poses_txt is None
        else {
            "poses": str(poses_txt),
            "pose_times": str(pose_times_txt),
            "gyro": _all_or_none([wr.get("motion_gyro") for wr in worker_results]),
            "gyro_bias_rad_s": None if gyro_bias is None else [float(v) for v in gyro_bias],
            "stamp_late_ms": (bundle.get("clock") or {}).get("stamp_late_ms"),
        },
        "static_affine": None
        if static_affine is None
        else {"scale": static_affine[0], "bias_px": static_affine[1]},
        "gpus": gpu_list,
        "n_targets": None if targets_sorted is None else len(targets_sorted),
        "n_processed": total_proc,
        "n_skipped_existing": total_skip,
        "n_missing": None
        if targets_sorted is None
        else len(targets_sorted) - (total_proc + total_skip),
        "elapsed_sec": round(elapsed, 2),
        "effective_fps": round(total_proc / max(elapsed, 1e-6), 2),
        "depth_encoding": {
            "format": "16-bit lossless PNG (uint16)",
            "unit": "millimeters (depth_m = uint16 / 1000.0)",
            "invalid_value": 0,
            "min_depth_m": min_depth_m,
            "max_depth_m": max_depth_m,
        },
        "metrics": _summarize_records(all_records),
    }

    (out_seq / "manifest.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    (out_seq / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def copy_calibration_files_to_release(
    out_root: PathLike,
    nerian_yaml: PathLike,
    bundle_yaml: PathLike,
    pylon_yaml: Optional[PathLike],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Copy confirmed calibration files and write depth release metadata at root.

    ``pylon_yaml=None`` (Basler lens taken from the calibration file) copies no lens file.
    """
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    for src, dst_name in [
        (nerian_yaml, "nerian_camera_info.yaml"),
        (pylon_yaml, "pylon_camera_info.yaml"),
        (bundle_yaml, "calibration_bundle.yaml"),
    ]:
        if src is None:
            continue
        src_p = Path(src)
        if src_p.exists():
            shutil.copy2(src_p, root / dst_name)
    if extra_meta is not None:
        (root / "depth_release_metadata.yaml").write_text(
            yaml.safe_dump(extra_meta, sort_keys=False), encoding="utf-8"
        )


def _sample_seq_for_rig_calib(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and run stereo inference on a stratified sample of one sequence for static rig calibration."""
    gpu_id = cfg["gpu_id"]
    if gpu_id is not None and int(gpu_id) >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    bundle = yaml.safe_load(Path(cfg["bundle_yaml"]).read_text(encoding="utf-8"))
    calib = load_depth_calibration(
        cfg["nerian_yaml"],
        cfg["bundle_yaml"],
        cfg.get("pylon_yaml"),
        sequence=bundle_sequence_key(bundle, cfg.get("seq_name"), cfg.get("bag_path")),
    )
    backend = _build_backend(
        cfg["model_name"],
        cfg.get("model_path"),
        cfg.get("scale_mode", "auto"),
        cfg.get("input_size"),
    )

    samples: List[Dict[str, Any]] = []
    for item in iter_synced_stereo_frames(
        cfg["bag_path"],
        target_frames=cfg["target_frames"],
        max_nerian_pair_dt=0.005,
        max_target_slop=0.08,
        max_os1_slop=0.10,
        include_os1=True,
    ):
        if item["os1_points"] is None or item["os1_points"].shape[0] == 0:
            continue
        rl, rr = calib.rectifier.rectify(item["img_left"], item["img_right"])
        disp_raw, _ = backend.predict(rl, rr)
        os1_proj = calib.rectifier.project_lidar_to_rect(
            item["os1_points"], calib.T_left_os1, min_depth=1.5, max_depth=45.0
        )
        samples.append(
            {
                "stem": item["stem"],
                "disp_raw": disp_raw.astype(np.float16),
                "disp_lidar": os1_proj["disp_map"].astype(np.float16),
                "u": os1_proj["u"],
                "v": os1_proj["v"],
                "depth": os1_proj["depth"].astype(np.float32),
                "disparity": os1_proj["disparity"].astype(np.float32),
            }
        )
    return {"seq": cfg["seq_name"], "fB": calib.rectifier.fB, "samples": samples}


def verify_static_rig_calibration_multi_seq(
    seq_configs: Sequence[Dict[str, Any]],
    nerian_yaml: PathLike,
    bundle_yaml: PathLike,
    pylon_yaml: Optional[PathLike],
    model_name: str = "bridgedepth",
    model_path: Optional[PathLike] = None,
    samples_per_seq: int = 25,
    gpus: Sequence[int] = (0,),
) -> Dict[str, Any]:
    """Fit and leave-one-sequence-out cross-validate static rig affine (a, b) across sequences.

    Each entry in ``seq_configs`` must contain ``{"seq": str, "bag_path": str, "target_frames": [(stem, ts), ...]}``.
    """
    gpu_list = list(gpus) if gpus else [-1]
    worker_cfgs = []
    for idx, sc in enumerate(seq_configs):
        targets = sorted(sc["target_frames"], key=lambda x: x[1])
        pick_idx = np.linspace(0, len(targets) - 1, min(samples_per_seq, len(targets)), dtype=int)
        picked = [targets[int(i)] for i in pick_idx]
        worker_cfgs.append(
            {
                "seq_name": sc["seq"],
                "bag_path": str(sc["bag_path"]),
                "target_frames": picked,
                "nerian_yaml": str(nerian_yaml),
                "bundle_yaml": str(bundle_yaml),
                "pylon_yaml": None if pylon_yaml is None else str(pylon_yaml),
                "model_name": model_name,
                "model_path": None if model_path is None else str(model_path),
                "gpu_id": gpu_list[idx % len(gpu_list)],
            }
        )

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(len(gpu_list), len(worker_cfgs))) as pool:
        seq_outputs = pool.map(_sample_seq_for_rig_calib, worker_cfgs)

    by_seq = {o["seq"]: o["samples"] for o in seq_outputs}
    fB = float(seq_outputs[0]["fB"])
    seq_names = [o["seq"] for o in seq_outputs]

    def _eval_seq(samples: List[Dict[str, Any]], scale: float, bias: float) -> Dict[str, float]:
        maes, meds, epes, biases, w25s = [], [], [], [], []
        for s in samples:
            d = apply_static_disparity_affine(
                s["disp_raw"].astype(np.float32), scale=scale, bias_px=bias
            )
            gt = {
                "u": s["u"],
                "v": s["v"],
                "depth": s["depth"].astype(np.float64),
                "disparity": s["disparity"].astype(np.float64),
            }
            ev = evaluate_disparity_against_gt(d, gt, fB, max_eval_depth=40.0)
            ov = ev.get("overall", {})
            if ov.get("n", 0) > 0:
                maes.append(ov["mae_m"])
                meds.append(ov["med_err_m"])
                epes.append(ov["epe_px"])
                biases.append(ov["signed_disp_bias_px"])
                w25s.append(ov["within_25cm_pct"])
        return {
            "n_frames": len(maes),
            "mae_m": round(float(np.mean(maes)), 4) if maes else 0.0,
            "med_err_m": round(float(np.mean(meds)), 4) if meds else 0.0,
            "epe_px": round(float(np.mean(epes)), 4) if epes else 0.0,
            "signed_bias_px": round(float(np.mean(biases)), 4) if biases else 0.0,
            "within_25cm_pct": round(float(np.mean(w25s)), 2) if w25s else 0.0,
        }

    # Global fit across all sequences
    all_ds = [s["disp_raw"].astype(np.float32) for sn in seq_names for s in by_seq[sn]]
    all_dl = [s["disp_lidar"].astype(np.float32) for sn in seq_names for s in by_seq[sn]]
    global_fit = fit_static_rig_affine(all_ds, all_dl)

    # Per-sequence individual fits + Leave-One-Sequence-Out (LOSO) CV
    per_seq_fit: Dict[str, Any] = {}
    loso_cv: Dict[str, Any] = {}
    for held_seq in seq_names:
        ds_s = [s["disp_raw"].astype(np.float32) for s in by_seq[held_seq]]
        dl_s = [s["disp_lidar"].astype(np.float32) for s in by_seq[held_seq]]
        per_seq_fit[held_seq] = fit_static_rig_affine(ds_s, dl_s)

        train_ds = [
            s["disp_raw"].astype(np.float32)
            for sn in seq_names
            if sn != held_seq
            for s in by_seq[sn]
        ]
        train_dl = [
            s["disp_lidar"].astype(np.float32)
            for sn in seq_names
            if sn != held_seq
            for s in by_seq[sn]
        ]
        tr_fit = fit_static_rig_affine(train_ds, train_dl)
        ev_raw = _eval_seq(by_seq[held_seq], 1.0, 0.0)
        ev_loso = _eval_seq(by_seq[held_seq], tr_fit["scale"], tr_fit["bias_px"])
        loso_cv[held_seq] = {
            "train_fit": tr_fit,
            "heldout_raw": ev_raw,
            "heldout_static_calibrated": ev_loso,
        }

    mean_raw_mae = round(
        float(np.mean([loso_cv[s]["heldout_raw"]["mae_m"] for s in seq_names])), 4
    )
    mean_cal_mae = round(
        float(np.mean([loso_cv[s]["heldout_static_calibrated"]["mae_m"] for s in seq_names])), 4
    )
    mean_raw_med = round(
        float(np.mean([loso_cv[s]["heldout_raw"]["med_err_m"] for s in seq_names])), 4
    )
    mean_cal_med = round(
        float(np.mean([loso_cv[s]["heldout_static_calibrated"]["med_err_m"] for s in seq_names])), 4
    )

    return {
        "model_name": model_name,
        "sequences": seq_names,
        "samples_per_seq": {s: len(by_seq[s]) for s in seq_names},
        "global_static_affine": global_fit,
        "per_sequence_affine": per_seq_fit,
        "leave_one_sequence_out_cv": loso_cv,
        "loso_summary": {
            "raw_mean_mae_m": mean_raw_mae,
            "static_cal_mean_mae_m": mean_cal_mae,
            "raw_mean_med_m": mean_raw_med,
            "static_cal_mean_med_m": mean_cal_med,
        },
    }
