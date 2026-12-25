"""Command-line interface for RELLIS-3D multi-sensor calibration recovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .geometry import (
    CameraModel,
    StereoModel,
    invert_se3,
    load_poses_txt,
    load_rellis_os1_to_cam,
    load_rellis_vel_to_os1,
    save_kitti_calib,
    save_rellis_os1_to_cam,
    save_rellis_vel_to_os1,
)
from .imu_calib import calibrate_imu_to_imu, calibrate_imu_to_lidar
from .intrinsics import (
    calibrate_mono_checkerboard,
    calibrate_stereo_checkerboard,
    refine_stereo_targetless,
)
from .io_rellis import load_imu_csv, load_rellis_sequence
from .joint_graph import CalibrationEdge, optimize_calibration_graph
from .lidar_camera import (
    calibrate_lidar_to_camera,
    render_lidar_projection,
)
from .lidar_lidar import calibrate_lidar_to_lidar, render_lidar_alignment_bev
from .depth_pipeline import (
    ALL_PRODUCTS,
    collect_target_frames_from_dir,
    collect_target_frames_from_list,
    copy_calibration_files_to_release,
    generate_depth_for_sequence,
    static_affine_from_bundle,
)
from .rosbag_reader import extract_rellis_bag


def _parse_pattern(pat: str) -> Tuple[int, int]:
    parts = pat.lower().replace(",", "x").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected pattern like '9x6', got '{pat}'")
    return int(parts[0]), int(parts[1])


def _collect_images(directory: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _save_report(out_dir: Path, name: str, data: Dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def cmd_diagnose(args: argparse.Namespace) -> None:
    frames, meta = load_rellis_sequence(args.data, max_frames=args.max_frames, stride=args.stride)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"data": str(args.data), "num_frames": len(frames), "layout": meta.get("layout")}

    if args.vel2os1 and any(fr.vel_points is not None and fr.os1_points is not None for fr in frames):
        T_os1_vel = load_rellis_vel_to_os1(args.vel2os1)
        vel_clouds = [fr.vel_points for fr in frames if fr.vel_points is not None and fr.os1_points is not None]
        os1_clouds = [fr.os1_points for fr in frames if fr.vel_points is not None and fr.os1_points is not None]
        # Zero-iteration check of both direct and inverted transform
        res_direct = calibrate_lidar_to_lidar(
            vel_clouds, os1_clouds, T_os1_vel, corr_schedule=((1.0, 0),), auto_check_inverse=False
        )
        res_inv = calibrate_lidar_to_lidar(
            vel_clouds, os1_clouds, invert_se3(T_os1_vel), corr_schedule=((1.0, 0),), auto_check_inverse=False
        )
        report["vel2os1_check"] = {
            "direct_median_p2pl_m": round(res_direct.initial_median_p2pl_m, 5),
            "inverted_median_p2pl_m": round(res_inv.initial_median_p2pl_m, 5),
            "note": (
                "vel2os1.yaml stores T_os1_vel directly; do NOT invert it as in utils/lidar2img.ipynb."
                if res_direct.initial_median_p2pl_m <= res_inv.initial_median_p2pl_m
                else "Warning: inverted vel2os1 has lower error; verify YAML convention."
            ),
        }
        render_lidar_alignment_bev(vel_clouds[0], os1_clouds[0], T_os1_vel, out_dir / "diag_vel2os1_bev.png")

    if args.transforms and args.camera_info and any(fr.image is not None and fr.os1_points is not None for fr in frames):
        T_cam_os1 = load_rellis_os1_to_cam(args.transforms)
        cam = CameraModel.from_camera_info_txt(args.camera_info)
        res = calibrate_lidar_to_camera(
            frames, T_cam_os1, cam, mode="hybrid", max_iter_coarse=0, max_iter_fine=0
        )
        report["os1_to_cam_check"] = {
            "initial_loss": round(res.initial_loss, 4),
            "semantic_acc": None if res.initial_semantic_acc is None else round(res.initial_semantic_acc, 4),
            "edge_dist_px": None if res.initial_edge_dist_px is None else round(res.initial_edge_dist_px, 3),
        }
        f0 = next(fr for fr in frames if fr.image is not None and fr.os1_points is not None)
        render_lidar_projection(f0.image, f0.os1_points, T_cam_os1, cam, out_dir / "diag_os1_to_cam.png")

    rpath = _save_report(out_dir, "diagnose_report.json", report)
    print(json.dumps(report, indent=2))
    print(f"Saved diagnostic report to {rpath}")


def cmd_lidar2lidar(args: argparse.Namespace) -> None:
    frames, _ = load_rellis_sequence(
        args.data, max_frames=args.max_frames, stride=args.stride, require_velodyne=True
    )
    vel_clouds = [fr.vel_points for fr in frames if fr.vel_points is not None and fr.os1_points is not None]
    os1_clouds = [fr.os1_points for fr in frames if fr.vel_points is not None and fr.os1_points is not None]
    T_init = load_rellis_vel_to_os1(args.init) if args.init else np.diag([-1.0, -1.0, 1.0, 1.0])

    res = calibrate_lidar_to_lidar(
        source_clouds=vel_clouds,
        target_clouds=os1_clouds,
        T_init=T_init,
        voxel_size=args.voxel_size,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_rellis_vel_to_os1(out_dir / "vel2os1_recovered.yaml", res.T_target_source)
    render_lidar_alignment_bev(vel_clouds[0], os1_clouds[0], T_init, out_dir / "vel2os1_before_bev.png")
    render_lidar_alignment_bev(
        vel_clouds[0], os1_clouds[0], res.T_target_source, out_dir / "vel2os1_after_bev.png"
    )
    _save_report(out_dir, "lidar2lidar_report.json", res.summary())
    print(json.dumps(res.summary(), indent=2))


def cmd_lidar2cam(args: argparse.Namespace) -> None:
    frames, _ = load_rellis_sequence(
        args.data, max_frames=args.max_frames, stride=args.stride, require_image=True
    )
    T_init = load_rellis_os1_to_cam(args.init)
    cam = (
        CameraModel.from_yaml(args.camera_info)
        if str(args.camera_info).endswith((".yaml", ".yml"))
        else CameraModel.from_camera_info_txt(args.camera_info)
    )

    res = calibrate_lidar_to_camera(
        frames=frames,
        T_init=T_init,
        camera=cam,
        mode=args.mode,
        optimize_translation=not args.rot_only,
        optimize_intrinsics=args.optimize_intrinsics,
        rot_prior_deg=args.rot_prior_deg,
        trans_reg_weight=args.trans_reg,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_rellis_os1_to_cam(out_dir / "transforms_recovered.yaml", res.T_cam_lidar)
    save_kitti_calib(out_dir / "calib_recovered.txt", res.T_cam_lidar, res.camera)
    res.camera.to_camera_info_txt(out_dir / "camera_info_recovered.txt")
    res.camera.to_yaml(out_dir / "camera_info_recovered.yaml")

    f0 = next(fr for fr in frames if fr.image is not None and fr.os1_points is not None)
    render_lidar_projection(f0.image, f0.os1_points, T_init, cam, out_dir / "os1_to_cam_before.png")
    render_lidar_projection(
        f0.image, f0.os1_points, res.T_cam_lidar, res.camera, out_dir / "os1_to_cam_after.png"
    )
    _save_report(out_dir, "lidar2cam_report.json", res.summary())
    print(json.dumps(res.summary(), indent=2))


def cmd_intrinsics(args: argparse.Namespace) -> None:
    imgs = _collect_images(Path(args.images))
    res = calibrate_mono_checkerboard(
        imgs, pattern_size=args.pattern, square_size_m=args.square_size
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.camera.to_camera_info_txt(out_dir / "camera_info_recovered.txt")
    res.camera.to_yaml(out_dir / "camera_info_recovered.yaml")
    _save_report(out_dir, "intrinsics_report.json", res.summary())
    print(json.dumps(res.summary(), indent=2))


def cmd_stereo(args: argparse.Namespace) -> None:
    l_paths = _collect_images(Path(args.left))
    r_paths = _collect_images(Path(args.right))
    n = min(len(l_paths), len(r_paths), args.max_frames)
    l_paths, r_paths = l_paths[:n], r_paths[:n]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "checkerboard":
        stereo = calibrate_stereo_checkerboard(
            l_paths, r_paths, pattern_size=args.pattern, square_size_m=args.square_size
        )
        stereo.to_nerian_yaml(out_dir / "nerian_camera_info_recovered.yaml")
        summary = {"mode": "checkerboard", "baseline_m": stereo.baseline_m, "reprojection_error": stereo.reprojection_error}
        _save_report(out_dir, "stereo_report.json", summary)
        print(json.dumps(summary, indent=2))
    else:
        import cv2

        stereo_init = StereoModel.from_nerian_yaml(args.init)
        l_imgs = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in l_paths]
        r_imgs = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in r_paths]
        res = refine_stereo_targetless(stereo_init, left_images=l_imgs, right_images=r_imgs)
        res.stereo.to_nerian_yaml(out_dir / "nerian_camera_info_recovered.yaml")
        _save_report(out_dir, "stereo_report.json", res.summary())
        print(json.dumps(res.summary(), indent=2))


def cmd_imu(args: argparse.Namespace) -> None:
    imu_a = load_imu_csv(args.imu)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.imu_b:
        imu_b = load_imu_csv(args.imu_b)
        res = calibrate_imu_to_imu(imu_a, imu_b, max_offset_sec=args.max_offset_sec)
        _save_report(out_dir, "imu_to_imu_report.json", res.summary())
        print(json.dumps(res.summary(), indent=2))
    else:
        poses = load_poses_txt(args.poses)
        if args.timestamps:
            ts = np.loadtxt(args.timestamps, dtype=np.float64).ravel()
        else:
            ts = imu_a.timestamps[0] + np.arange(poses.shape[0], dtype=np.float64) / args.lidar_hz
        res = calibrate_imu_to_lidar(ts, poses, imu_a, max_offset_sec=args.max_offset_sec)
        _save_report(out_dir, "imu_to_lidar_report.json", res.summary())
        print(json.dumps(res.summary(), indent=2))


def cmd_extract_bag(args: argparse.Namespace) -> None:
    res = extract_rellis_bag(
        args.bag, args.out, max_frames=args.max_frames, sync_slop_sec=args.sync_slop, stride=args.stride
    )
    print(json.dumps(res, indent=2))


def cmd_generate_depth(args: argparse.Namespace) -> None:
    target_frames = None
    if args.target_dir:
        target_frames = collect_target_frames_from_dir(args.target_dir)
    elif args.target_list:
        target_frames = collect_target_frames_from_list(args.target_list, sequence=args.seq)

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip() != ""]
    products = [p.strip().lower() for p in args.products.split(",") if p.strip()]
    if args.static_scale is not None or args.static_bias is not None:
        static_affine = (
            1.0 if args.static_scale is None else float(args.static_scale),
            0.0 if args.static_bias is None else float(args.static_bias),
        )
    else:
        # constants stored in the calibration file (2026-12-24 and later), if it has them for this model
        static_affine = static_affine_from_bundle(args.bundle, args.model)
        if static_affine is not None:
            print(
                f"Static rig disparity constants from {Path(args.bundle).name}: "
                f"scale {static_affine[0]}, bias {static_affine[1]} px"
            )

    # Basler lens: the file given, else the calibration file, else the lens file of 12/22/2026
    pylon_yaml = args.pylon_yaml
    if pylon_yaml is None:
        import yaml

        bundle = yaml.safe_load(Path(args.bundle).read_text(encoding="utf-8"))
        if (bundle.get("cameras") or {}).get("pylon_camera") is None:
            pylon_yaml = "utils/example/pylon_camera_info.yaml"

    # scan poses for motion correction: a pose file, or the folder of a sequence in the pose release
    poses_txt = pose_times_txt = None
    if args.poses:
        poses_path = Path(args.poses)
        poses_txt = poses_path / "poses.txt" if poses_path.is_dir() else poses_path
        pose_times_txt = Path(args.pose_times) if args.pose_times else poses_txt.with_name("times.txt")
        for f in (poses_txt, pose_times_txt):
            if not f.is_file():
                raise SystemExit(f"generate-depth: pose file not found: {f}")
    elif args.pose_times:
        raise SystemExit("generate-depth: --pose-times needs --poses")

    out_root = Path(args.out)
    out_seq = out_root / args.seq if args.seq else out_root
    copy_calibration_files_to_release(
        out_root,
        nerian_yaml=args.nerian_yaml,
        bundle_yaml=args.bundle,
        pylon_yaml=pylon_yaml,
    )
    summary = generate_depth_for_sequence(
        bag_path=args.bag,
        out_seq_dir=out_seq,
        nerian_yaml=args.nerian_yaml,
        bundle_yaml=args.bundle,
        pylon_yaml=pylon_yaml,
        poses_txt=poses_txt,
        pose_times_txt=pose_times_txt,
        seq_name=args.seq or Path(args.bag).stem,
        model_name=args.model,
        model_path=args.model_path,
        scale_mode=args.scale_mode,
        products=products,
        target_frames=target_frames,
        static_affine=static_affine,
        gpus=gpus,
        cpu_workers_per_gpu=args.cpu_workers,
        max_target_slop=args.target_slop,
        max_os1_slop=args.os1_slop,
        min_depth_m=args.min_depth,
        max_depth_m=args.max_depth,
        poisson_downsample=args.poisson_downsample,
        stride=args.stride,
        max_frames=args.max_frames,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))


def cmd_run_all(args: argparse.Namespace) -> None:
    """Run available calibration stages and enforce global consistency via SE(3) pose graph."""
    frames, _ = load_rellis_sequence(args.data, max_frames=args.max_frames, stride=args.stride)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges: List[CalibrationEdge] = []
    report: Dict[str, Any] = {}

    # 1. Velodyne <-> Ouster
    vel_pairs = [fr for fr in frames if fr.vel_points is not None and fr.os1_points is not None]
    if vel_pairs and args.vel2os1:
        T_v2o_init = load_rellis_vel_to_os1(args.vel2os1)
        res_ll = calibrate_lidar_to_lidar(
            [fr.vel_points for fr in vel_pairs],
            [fr.os1_points for fr in vel_pairs],
            T_v2o_init,
        )
        edges.append(CalibrationEdge("os1_lidar", "velodyne", res_ll.T_target_source, 0.015, 0.15))
        save_rellis_vel_to_os1(out_dir / "vel2os1_recovered.yaml", res_ll.T_target_source)
        report["vel2os1"] = res_ll.summary()

    # 2. Ouster <-> Basler Camera
    cam_pairs = [fr for fr in frames if fr.os1_points is not None and fr.image is not None]
    cam_model: Optional[CameraModel] = None
    if cam_pairs and args.transforms and args.camera_info:
        T_c2o_init = load_rellis_os1_to_cam(args.transforms)
        cam_model = CameraModel.from_camera_info_txt(args.camera_info)
        res_lc = calibrate_lidar_to_camera(
            cam_pairs, T_c2o_init, cam_model, mode=args.mode, optimize_intrinsics=args.optimize_intrinsics
        )
        # Edge stores T_parent_child = T_os1_pylon = inv(T_pylon_os1)
        edges.append(CalibrationEdge("os1_lidar", "pylon_camera", invert_se3(res_lc.T_cam_lidar), 0.03, 0.25))
        save_rellis_os1_to_cam(out_dir / "transforms_recovered.yaml", res_lc.T_cam_lidar)
        save_kitti_calib(out_dir / "calib_recovered.txt", res_lc.T_cam_lidar, res_lc.camera)
        res_lc.camera.to_camera_info_txt(out_dir / "camera_info_recovered.txt")
        report["os1_to_pylon"] = res_lc.summary()

        # Optional direct Velodyne -> Basler cycle-closing edge (requires >=5 frames for sparse VLP-32C)
        if len(vel_pairs) >= 5 and args.vel2os1 and "vel2os1" in report:
            T_cam_vel_init = res_lc.T_cam_lidar @ edges[0].T_parent_child
            vel_as_os1_frames = []
            from .io_rellis import RellisFrame

            for fr in vel_pairs:
                if fr.image is not None:
                    vel_as_os1_frames.append(
                        RellisFrame(frame_id=fr.frame_id, os1_points=fr.vel_points, image=fr.image)
                    )
            if len(vel_as_os1_frames) >= 5:
                res_vc = calibrate_lidar_to_camera(
                    vel_as_os1_frames,
                    T_cam_vel_init,
                    res_lc.camera,
                    mode="edge",
                    optimize_translation=False,
                    rot_prior_deg=3.0,
                )
                if float(res_vc.delta_from_init["rot_err_deg"]) <= 3.5:
                    edges.append(
                        CalibrationEdge("velodyne", "pylon_camera", invert_se3(res_vc.T_cam_lidar), 0.08, 0.6)
                    )
                report["vel_to_pylon_cycle"] = res_vc.summary()

    # 3. Joint pose-graph optimization
    if edges:
        graph = optimize_calibration_graph(edges, anchor="os1_lidar")
        graph.save_bundle(out_dir / "calibration_bundle.yaml", out_dir / "warthog_calibrated_sensors.urdf.xml")
        report["joint_graph"] = graph.summary()

    _save_report(out_dir, "run_all_report.json", report)
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m calibration",
        description="RELLIS-3D Multi-Sensor Calibration Recovery Toolkit",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # diagnose
    sp = sub.add_parser("diagnose", help="Diagnose existing calibration accuracy & conventions")
    sp.add_argument("--data", required=True, help="RELLIS-3D sequence dir, extracted bag dir, or utils/example")
    sp.add_argument("--transforms", help="Path to transforms.yaml (os1 -> pylon)")
    sp.add_argument("--vel2os1", help="Path to vel2os1.yaml (vel -> os1)")
    sp.add_argument("--camera-info", help="Path to camera_info.txt")
    sp.add_argument("--max-frames", type=int, default=10)
    sp.add_argument("--stride", type=int, default=1)
    sp.add_argument("--out", default="calibration_out/diagnose")
    sp.set_defaults(func=cmd_diagnose)

    # lidar2lidar
    sp = sub.add_parser("lidar2lidar", help="Targetless Velodyne <-> Ouster calibration (Point-to-Plane ICP)")
    sp.add_argument("--data", required=True)
    sp.add_argument("--init", help="Initial vel2os1.yaml")
    sp.add_argument("--voxel-size", type=float, default=0.20)
    sp.add_argument("--max-frames", type=int, default=20)
    sp.add_argument("--stride", type=int, default=5)
    sp.add_argument("--out", default="calibration_out/lidar2lidar")
    sp.set_defaults(func=cmd_lidar2lidar)

    # lidar2cam
    sp = sub.add_parser("lidar2cam", help="Targetless Ouster/Velodyne <-> Camera calibration")
    sp.add_argument("--data", required=True)
    sp.add_argument("--init", required=True, help="Initial transforms.yaml")
    sp.add_argument("--camera-info", required=True, help="Initial camera_info.txt or .yaml")
    sp.add_argument("--mode", choices=("hybrid", "semantic", "edge"), default="hybrid")
    sp.add_argument("--rot-only", action="store_true", help="Optimize rotation only (3-DOF)")
    sp.add_argument("--optimize-intrinsics", action="store_true", help="Jointly refine camera intrinsics")
    sp.add_argument("--rot-prior-deg", type=float, default=6.0)
    sp.add_argument("--trans-reg", type=float, default=0.05)
    sp.add_argument("--max-frames", type=int, default=20)
    sp.add_argument("--stride", type=int, default=5)
    sp.add_argument("--out", default="calibration_out/lidar2cam")
    sp.set_defaults(func=cmd_lidar2cam)

    # intrinsics
    sp = sub.add_parser("intrinsics", help="Monocular checkerboard intrinsic calibration")
    sp.add_argument("--images", required=True, help="Directory of checkerboard images")
    sp.add_argument("--pattern", type=_parse_pattern, default=(9, 6), help="Inner corners COLSxROWS")
    sp.add_argument("--square-size", type=float, default=0.10, help="Square size in meters")
    sp.add_argument("--out", default="calibration_out/intrinsics")
    sp.set_defaults(func=cmd_intrinsics)

    # stereo
    sp = sub.add_parser("stereo", help="Stereo calibration (targetless epipolar or checkerboard)")
    sp.add_argument("--left", required=True, help="Directory of left stereo images")
    sp.add_argument("--right", required=True, help="Directory of right stereo images")
    sp.add_argument("--init", help="Initial nerian_camera_info.yaml (required for targetless mode)")
    sp.add_argument("--mode", choices=("targetless", "checkerboard"), default="targetless")
    sp.add_argument("--pattern", type=_parse_pattern, default=(9, 6))
    sp.add_argument("--square-size", type=float, default=0.10)
    sp.add_argument("--max-frames", type=int, default=40)
    sp.add_argument("--out", default="calibration_out/stereo")
    sp.set_defaults(func=cmd_stereo)

    # imu
    sp = sub.add_parser("imu", help="Targetless IMU <-> LiDAR or Multi-IMU calibration + time offset")
    sp.add_argument("--imu", required=True, help="Primary IMU CSV (timestamp,wx,wy,wz,ax,ay,az)")
    sp.add_argument("--imu-b", help="Optional second IMU CSV for direct multi-IMU calibration")
    sp.add_argument("--poses", help="LiDAR poses.txt (required when --imu-b is not set)")
    sp.add_argument("--timestamps", help="Optional text file of pose timestamps (1 per line)")
    sp.add_argument("--lidar-hz", type=float, default=10.0, help="Fallback LiDAR rate if no timestamps file")
    sp.add_argument("--max-offset-sec", type=float, default=0.25)
    sp.add_argument("--out", default="calibration_out/imu")
    sp.set_defaults(func=cmd_imu)

    # extract-bag
    sp = sub.add_parser("extract-bag", help="Extract synced frames, IMU CSVs, and TF from ROS 1 bag")
    sp.add_argument("--bag", required=True, help="Path to RELLIS-3D .bag file")
    sp.add_argument("--max-frames", type=int, default=100)
    sp.add_argument("--stride", type=int, default=1)
    sp.add_argument("--sync-slop", type=float, default=0.05)
    sp.add_argument("--out", default="calibration_out/extracted_bag")
    sp.set_defaults(func=cmd_extract_bag)

    # generate-depth
    sp = sub.add_parser(
        "generate-depth",
        help="Multi-GPU neural stereo & Ouster-64 fused 16-bit mm PNG depth generation from ROS bag",
    )
    sp.add_argument("--bag", required=True, help="Path to RELLIS-3D merged ROS 1 .bag file")
    sp.add_argument("--out", required=True, help="Output release root directory")
    sp.add_argument(
        "--seq",
        default="",
        help="Sequence ID subfolder (e.g., 00000); also selects the per-sequence transforms of the "
        "calibration file (2026-12-24c: the Basler camera)",
    )
    sp.add_argument(
        "--nerian-yaml",
        default="utils/nerian_camera_info.yaml",
        help="Confirmed Nerian stereo calibration YAML",
    )
    sp.add_argument(
        "--bundle",
        required=True,
        help="Calibration file: calibration_bundle.yaml (12/22/2026) or calib_<release>.yaml",
    )
    sp.add_argument(
        "--pylon-yaml",
        default=None,
        help="Basler Pylon camera_info YAML or .txt. Default: the lens stored in the calibration "
        "file, or utils/example/pylon_camera_info.yaml if it stores none (12/22/2026)",
    )
    sp.add_argument(
        "--poses",
        default=None,
        help="Scan poses of the sequence (poses.txt, or the sequence folder of the pose release "
        "2026-12-24b, or poses_knots.txt of the knot archive together with --pose-times). "
        "Switches on the clock offsets of the calibration file and motion "
        "correction: Ouster points and fused depth are moved to the camera exposure times",
    )
    sp.add_argument(
        "--pose-times",
        default=None,
        help="Times of the scan poses, one per row (default: times.txt next to --poses)",
    )
    sp.add_argument(
        "--model",
        default="bridgedepth",
        help="Stereo model name (bridgedepth, fs_large, fs_small, raft, sgbm)",
    )
    sp.add_argument("--model-path", default=None, help="Optional explicit local ONNX file path")
    sp.add_argument("--scale-mode", default="auto", choices=("auto", "0_255", "0_1", "imagenet"))
    sp.add_argument(
        "--products",
        default=",".join(ALL_PRODUCTS),
        help="Comma-separated outputs: rectified,pure,fused,basler",
    )
    sp.add_argument(
        "--target-dir",
        default=None,
        help="Match frames to timestamped PNG/JPG filenames in this directory (e.g. pylon_camera_node_label_id)",
    )
    sp.add_argument(
        "--target-list",
        default=None,
        help="Match frames to timestamped entries in a split .lst file",
    )
    sp.add_argument(
        "--static-scale",
        type=float,
        default=None,
        help="Static rig disparity scale a (d' = a*d + b). Default for scale and bias: the "
        "constants stored in the calibration file for this model, else none (1, 0)",
    )
    sp.add_argument("--static-bias", type=float, default=None, help="Static rig disparity bias b in px")
    sp.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g., '2,3', or '-1' for CPU)")
    sp.add_argument("--cpu-workers", type=int, default=8, help="CPU threads per GPU for fusion & PNG I/O")
    sp.add_argument("--target-slop", type=float, default=0.08, help="Max |t_nerian - t_target| sync slop (s)")
    sp.add_argument("--os1-slop", type=float, default=0.10, help="Max |t_os1 - t_nerian| sync slop (s)")
    sp.add_argument("--min-depth", type=float, default=0.5, help="Minimum valid depth (m)")
    sp.add_argument("--max-depth", type=float, default=65.5, help="Maximum valid depth (m, <=65.535)")
    sp.add_argument("--poisson-downsample", type=int, default=2, help="Screened Poisson solver grid factor")
    sp.add_argument("--stride", type=int, default=1, help="Frame stride when not using --target-dir/--target-list")
    sp.add_argument("--max-frames", type=int, default=None, help="Optional cap on frames to generate")
    sp.add_argument("--no-resume", action="store_true", help="Re-generate even if output PNGs exist")
    sp.set_defaults(func=cmd_generate_depth)

    # run-all
    sp = sub.add_parser("run-all", help="Run full multi-sensor calibration + joint pose-graph optimization")
    sp.add_argument("--data", required=True)
    sp.add_argument("--transforms", help="Initial transforms.yaml")
    sp.add_argument("--vel2os1", help="Initial vel2os1.yaml")
    sp.add_argument("--camera-info", help="Initial camera_info.txt")
    sp.add_argument("--mode", choices=("hybrid", "semantic", "edge"), default="hybrid")
    sp.add_argument("--optimize-intrinsics", action="store_true")
    sp.add_argument("--max-frames", type=int, default=20)
    sp.add_argument("--stride", type=int, default=5)
    sp.add_argument("--out", default="calibration_out/full")
    sp.set_defaults(func=cmd_run_all)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
