"""Comprehensive verification tests for RELLIS-3D multi-sensor calibration recovery."""

from __future__ import annotations

from pathlib import Path
import struct

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.geometry import (
    CameraModel,
    StereoModel,
    invert_se3,
    load_rellis_os1_to_cam,
    load_rellis_vel_to_os1,
    make_se3,
    perturb_left,
    save_rellis_os1_to_cam,
    save_rellis_vel_to_os1,
    se3_error,
    se3_exp,
    se3_log,
    skew,
    so3_exp,
    so3_log,
    transform_points,
)
from calibration.gps_calib import GpsStream, calibrate_gps_to_lidar, lla_to_enu
from calibration.imu_calib import calibrate_imu_to_imu, calibrate_imu_to_lidar
from calibration.intrinsics import calibrate_mono_checkerboard, refine_stereo_targetless
from calibration.io_rellis import ImuStream, load_example_frame
from calibration.joint_graph import CalibrationEdge, optimize_calibration_graph
from calibration.lidar_camera import calibrate_lidar_to_camera
from calibration.lidar_lidar import calibrate_lidar_to_lidar
from calibration.rosbag_reader import decode_ros1_imu, iter_ros1_bag


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = REPO_ROOT / "utils" / "example"
NERIAN_YAML = REPO_ROOT / "utils" / "nerian_camera_info.yaml"


# ---------------------------------------------------------------------------
# 1. Geometry, Projection Parity & RELLIS-3D I/O
# ---------------------------------------------------------------------------


def test_se3_lie_roundtrip_and_opencv_projection_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    for _ in range(10):
        xi = rng.uniform(-0.8, 0.8, size=6)
        T = se3_exp(xi)
        np.testing.assert_allclose(T @ invert_se3(T), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(se3_exp(se3_log(T)), T, atol=1e-10)

    cam = CameraModel.from_camera_info_txt(EXAMPLE_DIR / "camera_info.txt")
    T_cam_os1 = load_rellis_os1_to_cam(EXAMPLE_DIR / "transforms.yaml")
    pts_cam = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 25.0], size=(200, 3))
    pts_os1 = transform_points(invert_se3(T_cam_os1), pts_cam)

    uv_ours, _, valid = cam.project(pts_os1, T_cam_os1)
    rvec, _ = cv2.Rodrigues(T_cam_os1[:3, :3])
    uv_cv, _ = cv2.projectPoints(pts_os1, rvec, T_cam_os1[:3, 3], cam.K, cam.dist)
    uv_cv = uv_cv.reshape(-1, 2)
    assert np.count_nonzero(valid) > 100
    np.testing.assert_allclose(uv_ours[valid], uv_cv[valid], atol=1e-6)

    # Roundtrip save/load RELLIS YAML files
    save_rellis_os1_to_cam(tmp_path / "transforms.yaml", T_cam_os1)
    np.testing.assert_allclose(load_rellis_os1_to_cam(tmp_path / "transforms.yaml"), T_cam_os1, atol=1e-7)

    T_os1_vel = load_rellis_vel_to_os1(EXAMPLE_DIR / "vel2os1.yaml")
    save_rellis_vel_to_os1(tmp_path / "vel2os1.yaml", T_os1_vel)
    np.testing.assert_allclose(load_rellis_vel_to_os1(tmp_path / "vel2os1.yaml"), T_os1_vel, atol=1e-7)


# ---------------------------------------------------------------------------
# 2. Targetless LiDAR-to-LiDAR Recovery (Synthetic + Real Example)
# ---------------------------------------------------------------------------


def test_lidar_to_lidar_synthetic_recovery() -> None:
    rng = np.random.default_rng(7)
    # Build rich 3D scene: ground plane + 2 angled walls + vertical pillar (constrains all 6 DOF)
    g_xy = rng.uniform(-15.0, 15.0, size=(3000, 2))
    ground = np.column_stack([g_xy, -1.2 + 0.01 * np.sin(g_xy[:, 0])])

    w1_xz = rng.uniform([-10.0, -1.2], [10.0, 4.0], size=(1500, 2))
    wall1 = np.column_stack([w1_xz[:, 0], np.full(1500, 8.0), w1_xz[:, 1]])

    w2_yz = rng.uniform([-10.0, -1.2], [10.0, 4.0], size=(1500, 2))
    wall2 = np.column_stack([np.full(1500, -9.0), w2_yz[:, 0], w2_yz[:, 1]])

    # Angled ramp / slope for extra vertical+longitudinal constraint
    r_xy = rng.uniform([2.0, -8.0], [12.0, 2.0], size=(1000, 2))
    ramp = np.column_stack([r_xy, -1.2 + 0.35 * (r_xy[:, 0] - 2.0)])

    target_pts = np.vstack([ground, wall1, wall2, ramp])

    # Ground-truth T_os1_vel (180 deg yaw + offset)
    R_gt = Rotation.from_euler("xyz", [0.4, -0.6, 179.7], degrees=True).as_matrix()
    t_gt = np.array([-0.252, 0.005, -0.092])
    T_gt = make_se3(R_gt, t_gt)

    # Source cloud is target observed from Velodyne frame + realistic 1 cm noise
    src_pts = transform_points(invert_se3(T_gt), target_pts) + rng.normal(0.0, 0.01, size=target_pts.shape)

    # Corrupt initial guess by ~2.5 deg and ~18 cm
    delta_bad = np.array([0.12, -0.09, 0.10, np.radians(1.5), np.radians(-1.3), np.radians(1.8)])
    T_init = perturb_left(T_gt, delta_bad)

    res = calibrate_lidar_to_lidar([src_pts], [target_pts], T_init, voxel_size=0.25)
    err = se3_error(res.T_target_source, T_gt)
    assert err["rot_err_deg"] < 0.15, f"Rotation error too high: {err}"
    assert err["trans_err_m"] < 0.015, f"Translation error too high: {err}"
    assert res.final_median_p2pl_m < 0.02


def test_lidar_to_lidar_real_example_and_inversion_detection() -> None:
    fr = load_example_frame(EXAMPLE_DIR)
    T_yaml = load_rellis_vel_to_os1(EXAMPLE_DIR / "vel2os1.yaml")

    # Pass the mistakenly-inverted transform (as in utils/lidar2img.ipynb)
    res_from_inv = calibrate_lidar_to_lidar(
        [fr.vel_points], [fr.os1_points], invert_se3(T_yaml), voxel_size=0.20, auto_check_inverse=True
    )
    assert res_from_inv.inverted_init_detected, "Should auto-detect inverted vel2os1.yaml!"
    assert res_from_inv.final_median_p2pl_m <= res_from_inv.initial_median_p2pl_m


# ---------------------------------------------------------------------------
# 3. Targetless LiDAR-to-Camera Recovery (Real Example with Perturbation)
# ---------------------------------------------------------------------------


def test_lidar_to_camera_hybrid_recovery_on_perturbed_example() -> None:
    fr = load_example_frame(EXAMPLE_DIR)
    cam = CameraModel.from_camera_info_txt(EXAMPLE_DIR / "camera_info.txt")
    T_ref = load_rellis_os1_to_cam(EXAMPLE_DIR / "transforms.yaml")

    # Inject a substantial calibration error: +2.0 deg X, -2.2 deg Y, +1.5 deg Z rotation
    delta_err = np.array([0.0, 0.0, 0.0, np.radians(2.0), np.radians(-2.2), np.radians(1.5)])
    T_corrupted = perturb_left(T_ref, delta_err)

    res = calibrate_lidar_to_camera(
        [fr],
        T_corrupted,
        cam,
        mode="hybrid",
        optimize_translation=False,
        rot_prior_deg=5.0,
    )
    err_before = se3_error(T_corrupted, T_ref)["rot_err_deg"]
    err_after = se3_error(res.T_cam_lidar, T_ref)["rot_err_deg"]
    R_err_cam = res.T_cam_lidar[:3, :3] @ T_ref[:3, :3].T
    pitch_yaw_roll = Rotation.from_matrix(R_err_cam).as_euler("xyz", degrees=True)
    assert res.final_loss < res.initial_loss * 0.70
    assert res.final_semantic_acc is not None and res.initial_semantic_acc is not None
    assert res.final_semantic_acc > res.initial_semantic_acc + 0.20
    assert abs(pitch_yaw_roll[0]) < 0.35, f"Pitch err too high: {pitch_yaw_roll}"
    assert abs(pitch_yaw_roll[1]) < 0.35, f"Yaw err too high: {pitch_yaw_roll}"
    assert err_after < err_before * 0.5, f"Expected >50% recovery from {err_before:.2f} deg, got {err_after:.2f} deg"


def test_lidar_to_camera_label_free_edge_recovery_synthetic() -> None:
    """Verify label-free 3D depth-edge to 2D image-edge recovery on a synthetic structured scene."""
    from calibration.io_rellis import RellisFrame

    cam = CameraModel(fx=1000.0, fy=1000.0, cx=400.0, cy=300.0, width=800, height=600)
    # Standard Z-up LiDAR (+X forward, +Y left, +Z up) -> optical camera (+X right, +Y down, +Z forward)
    R_cam_lidar = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    T_gt = make_se3(R_cam_lidar, np.array([0.0, 0.0, 0.0]))

    # Render clean dark boxes on bright background with exact 3D foreground depth edges
    img = np.full((600, 800, 3), 230, dtype=np.uint8)
    boxes = [
        (-2.2, -1.0, -1.2, 1.0, 8.0),
        (0.8, 2.0, -1.5, 0.8, 9.0),
        (-0.5, 0.5, 0.2, 1.6, 10.0),
    ]
    pts_cam_list = []
    bx, by = np.meshgrid(np.linspace(-9.0, 9.0, 240), np.linspace(-7.0, 7.0, 120))
    pts_cam_list.append(np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, 20.0)]))
    for x0, x1, y0, y1, z in boxes:
        u0 = int(cam.fx * x0 / z + cam.cx)
        u1 = int(cam.fx * x1 / z + cam.cx)
        v0 = int(cam.fy * y0 / z + cam.cy)
        v1 = int(cam.fy * y1 / z + cam.cy)
        cv2.rectangle(img, (u0, v0), (u1, v1), (30, 30, 30), -1)
        gx, gy = np.meshgrid(np.linspace(x0, x1, 60), np.linspace(y0, y1, 60))
        pts_cam_list.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)]))

    cloud_cam = np.vstack(pts_cam_list)
    cloud_lidar = transform_points(invert_se3(T_gt), cloud_cam).astype(np.float32)
    cloud4 = np.column_stack([cloud_lidar, np.ones(cloud_lidar.shape[0], dtype=np.float32)])

    fr = RellisFrame(frame_id="syn0", os1_points=cloud4, image=img)
    T_bad = perturb_left(T_gt, np.array([0.0, 0.0, 0.0, np.radians(1.6), np.radians(-1.8), np.radians(1.4)]))
    res = calibrate_lidar_to_camera([fr], T_bad, cam, mode="edge", optimize_translation=False, rot_prior_deg=4.0)
    err_after = se3_error(res.T_cam_lidar, T_gt)["rot_err_deg"]
    assert res.final_edge_dist_px is not None and res.initial_edge_dist_px is not None
    assert res.final_edge_dist_px < res.initial_edge_dist_px * 0.35
    assert err_after < 0.25, f"Label-free edge recovery error {err_after:.3f} deg"


# ---------------------------------------------------------------------------
# 4. Targetless Stereo Refinement & Monocular Checkerboard Recovery
# ---------------------------------------------------------------------------


def test_stereo_targetless_epipolar_recovery() -> None:
    stereo_gt = StereoModel.from_nerian_yaml(NERIAN_YAML)
    rng = np.random.default_rng(123)

    # Generate 3D points visible in both Nerian stereo cameras
    pts_l = np.column_stack(
        [
            rng.uniform(-3.0, 3.0, 300),
            rng.uniform(-2.0, 2.0, 300),
            rng.uniform(2.5, 18.0, 300),
        ]
    )
    pts_r = transform_points(stereo_gt.T_right_left, pts_l)
    # Normalized coordinates with 0.2 px noise
    f_px = stereo_gt.left.fx
    n1 = pts_l[:, :2] / pts_l[:, 2:3] + rng.normal(0.0, 0.2 / f_px, size=(300, 2))
    n2 = pts_r[:, :2] / pts_r[:, 2:3] + rng.normal(0.0, 0.2 / f_px, size=(300, 2))

    # Corrupt stereo rotation by (1.5, -1.2, 0.9) degrees
    R_bad = so3_exp(np.radians([1.5, -1.2, 0.9])) @ stereo_gt.R
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        stereo_gt.left.K,
        stereo_gt.left.dist,
        stereo_gt.right.K,
        stereo_gt.right.dist,
        (stereo_gt.left.width, stereo_gt.left.height),
        R_bad,
        np.asarray(stereo_gt.T, dtype=np.float64).reshape(3, 1),
        alpha=0,
    )
    stereo_bad = StereoModel(
        left=stereo_gt.left.copy(),
        right=stereo_gt.right.copy(),
        R=R_bad,
        T=stereo_gt.T.copy(),
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
    )

    res = refine_stereo_targetless(stereo_bad, correspondences=(n1, n2), optimize_translation_dir=True)
    rot_err = float(np.degrees(np.linalg.norm(so3_log(stereo_gt.R.T @ res.stereo.R))))
    assert res.initial_vert_disparity_px > 5.0
    assert res.final_vert_disparity_px < 0.5
    assert rot_err < 0.15, f"Stereo rotation recovery error {rot_err:.3f} deg"


def test_mono_checkerboard_calibration_synthetic() -> None:
    w, h = 800, 600
    K_gt = np.array([[720.0, 0.0, 405.0], [0.0, 718.0, 298.0], [0.0, 0.0, 1.0]])
    D_gt = np.array([-0.12, 0.03, 0.001, -0.001, 0.0])

    # Render a crisp checkerboard texture (10x7 squares => 9x6 inner corners)
    sq_px = 60
    board_tex = np.full((7 * sq_px, 10 * sq_px), 235, dtype=np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board_tex[r * sq_px : (r + 1) * sq_px, c * sq_px : (c + 1) * sq_px] = 20
    # Add white border so detector cleanly finds outer corners
    pad = 40
    board_tex = cv2.copyMakeBorder(board_tex, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=245)
    bh, bw = board_tex.shape

    # Map pixel grid in camera back onto board plane via inverse projection
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_px = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 1, 2)
    undist_rays = cv2.undistortPoints(pts_px, K_gt, D_gt).reshape(h, w, 2)
    rays = np.concatenate([undist_rays, np.ones((h, w, 1), dtype=np.float32)], axis=-1)

    poses = [
        ([0.10, -0.15, 0.05], [-0.45, -0.32, 1.45]),
        ([-0.22, 0.18, -0.08], [-0.40, -0.35, 1.55]),
        ([0.25, 0.22, 0.12], [-0.50, -0.28, 1.50]),
        ([-0.18, -0.24, 0.15], [-0.42, -0.30, 1.40]),
        ([0.05, 0.30, -0.18], [-0.48, -0.34, 1.65]),
        ([0.30, -0.05, 0.10], [-0.44, -0.26, 1.50]),
        ([-0.28, 0.08, -0.12], [-0.46, -0.36, 1.55]),
        ([0.15, -0.28, -0.06], [-0.38, -0.30, 1.48]),
    ]
    imgs = []
    sq_m = 0.10
    for rvec, tvec in poses:
        R = so3_exp(np.array(rvec, dtype=np.float64))
        t = np.array(tvec, dtype=np.float64)
        # Ray-plane intersection: R^T (s * ray - t) has z=0 => s = (r3^T t) / (r3^T ray)
        n_c = R[:, 2]
        denom = np.einsum("hwk,k->hw", rays, n_c)
        s = float(np.dot(n_c, t)) / np.where(np.abs(denom) > 1e-4, denom, 1e-4)
        p_c = rays * s[:, :, None] - t[None, None, :]
        p_b = np.einsum("ji,hwj->hwi", R, p_c)  # board coords in meters
        map_x = (p_b[:, :, 0] / sq_m * sq_px + pad).astype(np.float32)
        map_y = (p_b[:, :, 1] / sq_m * sq_px + pad).astype(np.float32)
        warped = cv2.remap(board_tex, map_x, map_y, cv2.INTER_LINEAR, borderValue=128)
        imgs.append(warped)

    res = calibrate_mono_checkerboard(imgs, pattern_size=(9, 6), square_size_m=sq_m)
    assert res.used_images >= 6
    assert res.rms_reproj_px < 0.5
    assert abs(res.camera.fx - 720.0) < 6.0
    assert abs(res.camera.fy - 718.0) < 6.0
    assert abs(res.camera.dist[0] - D_gt[0]) < 0.03


# ---------------------------------------------------------------------------
# 5. IMU <-> IMU and IMU <-> LiDAR Hand-Eye + Time Offset + Lever Arm
# ---------------------------------------------------------------------------


def test_imu_to_imu_and_imu_to_lidar_recovery() -> None:
    rng = np.random.default_rng(99)

    # Rich 3-axis smooth excitation trajectory over 20 seconds
    dt_imu = 0.005  # 200 Hz
    t_imu = np.arange(0.0, 20.0, dt_imu)
    dt_lidar = 0.05  # 20 Hz
    t_lidar = np.arange(0.5, 19.5, dt_lidar)

    # Ground truth Euler angles(t) and position(t) of LiDAR in World frame
    def _pose_and_derivs(t: np.ndarray):
        roll = 0.35 * np.sin(1.1 * t) + 0.15 * np.cos(2.3 * t)
        pitch = 0.30 * np.cos(0.9 * t) + 0.12 * np.sin(1.9 * t)
        yaw = 0.80 * np.sin(0.6 * t) + 0.25 * np.cos(1.5 * t)
        pos = np.column_stack(
            [
                3.0 * np.sin(0.5 * t) + 0.5 * np.cos(1.3 * t),
                2.5 * np.cos(0.4 * t) + 0.4 * np.sin(1.1 * t),
                0.6 * np.sin(0.8 * t),
            ]
        )
        pdd = np.column_stack(
            [
                -3.0 * 0.25 * np.sin(0.5 * t) - 0.5 * 1.69 * np.cos(1.3 * t),
                -2.5 * 0.16 * np.cos(0.4 * t) - 0.4 * 1.21 * np.sin(1.1 * t),
                -0.6 * 0.64 * np.sin(0.8 * t),
            ]
        )
        Rs = Rotation.from_euler("xyz", np.column_stack([roll, pitch, yaw])).as_matrix()
        return Rs, pos, pdd

    Rs_i, pos_i, pdd_i = _pose_and_derivs(t_imu)
    # Exact body angular velocity omega_L and angular accel alpha_L via numerical diff on dense grid
    omega_L = np.zeros((t_imu.size, 3))
    for k in range(1, t_imu.size - 1):
        omega_L[k] = so3_log(Rs_i[k - 1].T @ Rs_i[k + 1]) / (2.0 * dt_imu)
    omega_L[0] = omega_L[1]
    omega_L[-1] = omega_L[-2]
    alpha_L = np.gradient(omega_L, dt_imu, axis=0)

    # Ground truth T_lidar_imu, time offset, biases
    R_li_gt = Rotation.from_euler("xyz", [178.0, 2.5, -177.5], degrees=True).as_matrix()
    t_li_gt = np.array([0.45, -0.12, -0.07])
    dt_gt = 0.037  # +37 ms offset: t_imu_recorded = t_true + dt_gt
    bg_gt = np.array([0.015, -0.008, 0.012])
    ba_gt = np.array([0.04, -0.03, 0.02])
    g_W = np.array([0.0, 0.0, -9.80665])

    # Specific force at IMU position p_I = p_L + R_WL @ t_L_I
    accel_I = np.empty_like(omega_L)
    for k in range(t_imu.size):
        a_L_spec = Rs_i[k].T @ (pdd_i[k] - g_W)
        centrip_tang = np.cross(alpha_L[k], t_li_gt) + np.cross(
            omega_L[k], np.cross(omega_L[k], t_li_gt)
        )
        accel_I[k] = R_li_gt.T @ (a_L_spec + centrip_tang) + ba_gt

    gyro_I = omega_L @ R_li_gt + bg_gt[None, :]
    imu_vn = ImuStream(
        timestamps=t_imu + dt_gt,
        gyro=gyro_I + rng.normal(0.0, 0.002, size=gyro_I.shape),
        accel=accel_I + rng.normal(0.0, 0.01, size=accel_I.shape),
    )

    # Test 5A: Multi-IMU calibration (Ouster IMU vs VectorNav IMU)
    R_ab_gt = Rotation.from_euler("xyz", [-1.5, 179.0, 2.0], degrees=True).as_matrix()
    dt_ab_gt = -0.024
    bg_b_gt = np.array([-0.01, 0.02, -0.005])
    imu_os1 = ImuStream(
        timestamps=t_imu + dt_gt + dt_ab_gt,
        gyro=(gyro_I - bg_gt[None, :]) @ R_ab_gt + bg_b_gt[None, :] + rng.normal(0.0, 0.002, size=gyro_I.shape),
        accel=np.zeros_like(gyro_I),
    )
    res_ii = calibrate_imu_to_imu(imu_vn, imu_os1)
    rot_ii_err = float(np.degrees(np.linalg.norm(so3_log(R_ab_gt.T @ res_ii.R_a_b))))
    assert rot_ii_err < 0.1, f"IMU-IMU rotation error {rot_ii_err:.3f} deg"
    assert abs(res_ii.time_offset_sec - dt_ab_gt) < 0.0015

    # Test 5B: IMU <-> LiDAR hand-eye + time offset + lever arm
    Rs_L, pos_L, _ = _pose_and_derivs(t_lidar)
    poses_L = np.array([make_se3(R, p) for R, p in zip(Rs_L, pos_L)])
    T_prior_bad = make_se3(np.eye(3), np.array([0.2, 0.1, 0.1]))

    res_il = calibrate_imu_to_lidar(
        t_lidar,
        poses_L,
        imu_vn,
        T_lidar_imu_init=T_prior_bad,
        lever_arm_prior_weight=1e-4,
    )
    err_il = se3_error(res_il.T_lidar_imu, make_se3(R_li_gt, t_li_gt))
    assert err_il["rot_err_deg"] < 0.25, f"IMU-LiDAR rot error {err_il}"
    assert abs(res_il.time_offset_sec - dt_gt) < 0.003, f"dt={res_il.time_offset_sec} vs {dt_gt}"
    assert np.linalg.norm(res_il.gyro_bias - bg_gt) < 0.005
    assert res_il.lever_arm_observable
    assert err_il["trans_err_m"] < 0.03, f"Lever arm error {err_il}"


# ---------------------------------------------------------------------------
# 6. Joint SE(3) Pose Graph Loop-Closure Consistency
# ---------------------------------------------------------------------------


def test_joint_pose_graph_loop_closure(tmp_path: Path) -> None:
    T_os1_vel = make_se3(Rotation.from_euler("xyz", [0.0, 0.0, 180.0], degrees=True).as_matrix(), [-0.25, 0.0, -0.09])
    T_os1_cam = make_se3(Rotation.from_euler("xyz", [-90.0, 0.0, 90.0], degrees=True).as_matrix(), [-0.13, 0.04, -0.17])
    # Exact cycle edge: T_vel_cam = inv(T_os1_vel) @ T_os1_cam, perturbed slightly to simulate noise
    T_vel_cam_noisy = perturb_left(
        invert_se3(T_os1_vel) @ T_os1_cam,
        np.array([0.03, -0.02, 0.04, np.radians(0.8), np.radians(-0.6), np.radians(0.5)]),
    )

    edges = [
        CalibrationEdge("os1_lidar", "velodyne", T_os1_vel, sigma_trans_m=0.01, sigma_rot_deg=0.1),
        CalibrationEdge("os1_lidar", "pylon_camera", T_os1_cam, sigma_trans_m=0.02, sigma_rot_deg=0.2),
        CalibrationEdge("velodyne", "pylon_camera", T_vel_cam_noisy, sigma_trans_m=0.05, sigma_rot_deg=0.5),
    ]
    res = optimize_calibration_graph(edges, anchor="os1_lidar")
    assert res.final_max_rot_resid_deg <= res.initial_max_rot_resid_deg + 1e-6
    assert res.final_max_trans_resid_m <= res.initial_max_trans_resid_m + 1e-6

    # Check exact cycle identity on output poses
    T_cycle = res.get_relative("os1_lidar", "velodyne") @ res.get_relative("velodyne", "pylon_camera")
    np.testing.assert_allclose(T_cycle, res.get_relative("os1_lidar", "pylon_camera"), atol=1e-12)

    res.save_bundle(tmp_path / "bundle.yaml", tmp_path / "sensors.urdf.xml")
    assert (tmp_path / "bundle.yaml").exists()
    assert "<joint" in (tmp_path / "sensors.urdf.xml").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Pure-Python ROS 1 Bag v2.0 Parser
# ---------------------------------------------------------------------------


def test_pure_python_ros1_bag_parser(tmp_path: Path) -> None:
    def _pack_fields(kv: dict) -> bytes:
        chunks = []
        for k, v in kv.items():
            entry = k.encode("ascii") + b"=" + v
            chunks.append(struct.pack("<I", len(entry)) + entry)
        return b"".join(chunks)

    def _pack_record(header_kv: dict, data: bytes) -> bytes:
        h = _pack_fields(header_kv)
        return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data

    # Build serialized sensor_msgs/Imu payload
    frame_b = b"imu_link"
    imu_payload = (
        struct.pack("<IIII", 1, 1000, 500_000_000, len(frame_b))
        + frame_b
        + struct.pack("<4d", 0.0, 0.0, 0.0, 1.0)
        + struct.pack("<9d", *([0.0] * 9))
        + struct.pack("<3d", 0.1, -0.2, 0.3)
        + struct.pack("<9d", *([0.0] * 9))
        + struct.pack("<3d", 0.0, 0.0, 9.81)
        + struct.pack("<9d", *([0.0] * 9))
    )

    conn_data = _pack_fields({"topic": b"/vectornav/IMU", "type": b"sensor_msgs/Imu"})
    conn_rec = _pack_record(
        {"op": b"\x07", "conn": struct.pack("<I", 0), "topic": b"/vectornav/IMU"}, conn_data
    )
    msg_rec = _pack_record(
        {"op": b"\x02", "conn": struct.pack("<I", 0), "time": struct.pack("<II", 1000, 500_000_000)},
        imu_payload,
    )
    bag_path = tmp_path / "test.bag"
    bag_path.write_bytes(b"#ROSBAG V2.0\n" + conn_rec + msg_rec)

    msgs = list(iter_ros1_bag(bag_path, topics=["/vectornav/IMU"]))
    assert len(msgs) == 1
    assert msgs[0].topic == "/vectornav/IMU"
    decoded = decode_ros1_imu(msgs[0].raw)
    np.testing.assert_allclose(decoded["gyro"], (0.1, -0.2, 0.3), atol=1e-12)
    np.testing.assert_allclose(decoded["accel"], (0.0, 0.0, 9.81), atol=1e-12)


# ---------------------------------------------------------------------------
# 8. GPS (WGS84 -> ENU) to LiDAR World Alignment, Lever Arm & Time Offset
# ---------------------------------------------------------------------------


def test_gps_to_lidar_synthetic_recovery() -> None:
    rng = np.random.default_rng(2026)
    t_L = np.arange(0.0, 30.0, 0.2)
    # Turning + speed-varying trajectory so both forward lever arm t_x and time offset dt are decoupled
    def _traj(t: np.ndarray):
        s = t + 1.8 * np.sin(0.35 * t)  # varying forward speed
        x = 12.0 * np.sin(0.22 * s)
        y = 8.0 * np.sin(0.44 * s)
        z = 0.5 * np.sin(0.20 * s)
        yaw = np.arctan2(np.gradient(y, t), np.gradient(x, t))
        return x, y, z, yaw

    x, y, z, yaw = _traj(t_L)
    poses_L = np.array(
        [
            make_se3(Rotation.from_euler("xyz", [0.05 * np.sin(t), 0.04 * np.cos(t), yw]).as_matrix(), [px, py, pz])
            for t, px, py, pz, yw in zip(t_L, x, y, z, yaw)
        ]
    )

    R_enu_W_gt = Rotation.from_euler("xyz", [1.5, -2.0, 42.0], degrees=True).as_matrix()
    t_enu_W_gt = np.array([5.0, -3.0, 1.2])
    t_lg_gt = np.array([0.45, -0.20, -0.07])
    dt_gt = 0.065  # +65 ms offset

    t_g = np.arange(-0.5, 30.5, 0.02)
    x_g, y_g, z_g, yaw_g = _traj(t_g)
    enu_true = np.empty((t_g.size, 3))
    for k in range(t_g.size):
        R_k = Rotation.from_euler("xyz", [0.05 * np.sin(t_g[k]), 0.04 * np.cos(t_g[k]), yaw_g[k]]).as_matrix()
        p_ant = np.array([x_g[k], y_g[k], z_g[k]]) + R_k @ t_lg_gt
        enu_true[k] = R_enu_W_gt @ p_ant + t_enu_W_gt
    enu_noisy = enu_true + rng.normal(0.0, 0.015, size=enu_true.shape)

    lat0, lon0, alt0 = 30.6317, -96.4825, 45.0
    e0, _ = lla_to_enu(np.array([lat0, lat0 + 1e-4, lat0]), np.array([lon0, lon0, lon0 + 1e-4]), np.array([alt0, alt0, alt0]))
    lat_arr = lat0 + enu_noisy[:, 1] / (e0[1, 1] / 1e-4)
    lon_arr = lon0 + enu_noisy[:, 0] / (e0[2, 0] / 1e-4)
    alt_arr = alt0 + enu_noisy[:, 2]

    gps = GpsStream(timestamps=t_g + dt_gt, lat_deg=lat_arr, lon_deg=lon_arr, alt_m=alt_arr)
    res = calibrate_gps_to_lidar(
        t_L, poses_L, gps,
        t_lidar_gps_prior=np.array([0.0, 0.0, -0.07]),
        lever_arm_prior_weight=0.01,
        origin_lla=(lat0, lon0, alt0),
    )
    assert res.lever_arm_observable
    assert res.pos_rmse_horiz_m < 0.05
    assert abs(res.time_offset_sec - dt_gt) < 0.008
    assert np.linalg.norm(res.t_lidar_gps[:2] - t_lg_gt[:2]) < 0.04
    err_w = se3_error(res.T_enu_world, make_se3(R_enu_W_gt, t_enu_W_gt))
    assert err_w["rot_err_deg"] < 0.3


# ---------------------------------------------------------------------------
# 9. LiDAR-Stereo Disparity Fusion, Ring Splitting & Basler RGB-D Projection
# ---------------------------------------------------------------------------


def test_lidar_stereo_fusion_and_basler_projection() -> None:
    from calibration.stereo_fusion import (
        StereoRectifier,
        evaluate_disparity_against_gt,
        fuse_affine_disparity,
        fuse_lidar_only_completion,
        fuse_multiscale_residual,
        fuse_screened_poisson,
        project_depth_to_basler,
        split_ouster_rings,
    )

    h, w = 160, 224
    fB = 167.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Synthetic scene: tilted ground plane + crisp foreground box obstacle (depth step)
    disp_gt = 4.0 + 0.22 * yy  # disparity 4..39 px (~42m .. 4.3m)
    fg_box = (yy >= 45) & (yy < 110) & (xx >= 80) & (xx < 145)
    disp_gt[fg_box] = 32.0  # foreground box at ~5.2m

    # Synthetic textured image matching the box boundary
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    img[fg_box] = (40, 180, 50)

    # Corrupt stereo disparity with scale/bias drift + gentle spatial warp
    disp_stereo = (disp_gt - 1.35) / 1.04 + 0.8 * np.sin(xx / 45.0)
    disp_stereo = np.maximum(disp_stereo, 0.5).astype(np.float32)

    # Sparse LiDAR scanlines (every 8th row, every 2nd col) + 2% background parallax flyers
    rng = np.random.default_rng(7)
    disp_lidar = np.zeros((h, w), dtype=np.float32)
    mask_l = np.zeros((h, w), dtype=bool)
    mask_l[4::8, ::2] = True
    disp_lidar[mask_l] = disp_gt[mask_l] + rng.normal(0.0, 0.08, size=int(mask_l.sum())).astype(np.float32)
    # Inject background parallax flyers inside the foreground box (d_L << d_stereo)
    box_l = np.argwhere(mask_l & fg_box)
    for py, px in box_l[::10]:
        disp_lidar[py, px] = 8.0

    # Evaluate on held-out pixels (rows NOT in mask_l)
    vy, vx = np.where(~mask_l & (yy >= 12) & (yy < h - 8))
    z_gt_hold = fB / disp_gt[vy, vx].astype(np.float64)
    gt_proj = {
        "u": vx.astype(np.int32),
        "v": vy.astype(np.int32),
        "depth": z_gt_hold,
        "disparity": disp_gt[vy, vx].astype(np.float64),
    }

    ev_raw = evaluate_disparity_against_gt(disp_stereo, gt_proj, fB)
    d_aff, st_aff = fuse_affine_disparity(disp_stereo, disp_lidar)
    ev_aff = evaluate_disparity_against_gt(d_aff, gt_proj, fB)
    d_ms, _ = fuse_multiscale_residual(disp_stereo, disp_lidar, img)
    ev_ms = evaluate_disparity_against_gt(d_ms, gt_proj, fB)
    d_sp, st_sp = fuse_screened_poisson(disp_stereo, disp_lidar, img, downsample=1)
    ev_sp = evaluate_disparity_against_gt(d_sp, gt_proj, fB)
    d_lo, _ = fuse_lidar_only_completion(disp_lidar, img, downsample=1)
    ev_lo = evaluate_disparity_against_gt(d_lo, gt_proj, fB)

    assert st_aff.n_lidar_rejected > 0  # parallax flyers rejected
    assert ev_aff["overall"]["epe_px"] < ev_raw["overall"]["epe_px"] * 0.5
    assert ev_ms["overall"]["epe_px"] < ev_aff["overall"]["epe_px"]
    assert ev_sp["overall"]["epe_px"] < 0.25
    assert ev_sp["overall"]["mae_m"] < ev_raw["overall"]["mae_m"] * 0.15
    assert ev_sp["overall"]["mae_m"] < ev_lo["overall"]["mae_m"]
    assert st_sp.n_lidar_inliers > 0

    # Verify Ouster ring splitter on ordered 64x2048 cloud
    dummy_os1 = np.zeros((64 * 2048, 4), dtype=np.float32)
    in32, gt32 = split_ouster_rings(dummy_os1, keep_every=2, phase=0)
    assert in32.shape[0] == 32 * 2048 and gt32.shape[0] == 32 * 2048
    in16, gt48 = split_ouster_rings(dummy_os1, keep_every=4, phase=0)
    assert in16.shape[0] == 16 * 2048 and gt48.shape[0] == 48 * 2048

    # Verify dense depth projection to Basler frame preserves metric depth
    stereo = StereoModel.from_nerian_yaml(
        Path(__file__).resolve().parents[2] / "utils" / "nerian_camera_info.yaml"
    )
    rect = StereoRectifier(stereo)
    const_depth = np.full((rect.height, rect.width), 8.0, dtype=np.float32)
    basler = CameraModel(fx=1200.0, fy=1200.0, cx=400.0, cy=300.0, width=800, height=600)
    T_basler_left = make_se3(np.eye(3), [0.10, -0.15, 0.02])
    depth_b = project_depth_to_basler(const_depth, rect, T_basler_left, basler, splat_radius=1)
    valid_b = depth_b > 0.0
    assert np.count_nonzero(valid_b) > 10000
    assert abs(float(np.median(depth_b[valid_b])) - 8.02) < 0.15


def test_depth_png16_static_affine_and_indexed_bag(tmp_path: Path) -> None:
    from calibration.depth_pipeline import parse_timestamp_from_stem
    from calibration.rosbag_reader import (
        iter_ros1_bag_indexed,
        peek_ros1_header_stamp,
        read_ros1_bag_index,
    )
    from calibration.stereo_fusion import (
        ONNXStereoBackend,
        apply_static_disparity_affine,
        depth_to_uint16_mm,
        fit_static_rig_affine,
        load_depth_png16,
        save_depth_png16,
    )

    # 1. Scale-mode auto resolution (catches BridgeDepth 0_255 vs FoundationStereo 0_1)
    assert ONNXStereoBackend.resolve_scale_mode("bridgedepth", "auto") == "0_255"
    assert ONNXStereoBackend.resolve_scale_mode("raft", "auto") == "0_255"
    assert ONNXStereoBackend.resolve_scale_mode("fs_large", "auto") == "0_1"
    assert ONNXStereoBackend.resolve_scale_mode("bridgedepth", "0_1") == "0_1"

    # 2. 16-bit mm PNG depth roundtrip & invalid/out-of-range handling
    depth_in = np.array(
        [[0.0, np.nan, 0.05, 1.2345], [10.0, 65.5, 80.0, np.inf]], dtype=np.float32
    )
    u16 = depth_to_uint16_mm(depth_in, min_depth_m=0.1, max_depth_m=65.535)
    assert u16.dtype == np.uint16
    assert u16[0, 0] == 0 and u16[0, 1] == 0 and u16[0, 2] == 0 and u16[0, 3] == 1234
    assert u16[1, 0] == 10000 and u16[1, 1] == 65500 and u16[1, 2] == 0 and u16[1, 3] == 0

    png_path = save_depth_png16(tmp_path / "depth.png", depth_in, min_depth_m=0.1, max_depth_m=65.535)
    depth_rt = load_depth_png16(png_path)
    assert depth_rt.dtype == np.float32
    np.testing.assert_allclose(depth_rt[0, 3], 1.234, atol=1e-4)
    np.testing.assert_allclose(depth_rt[1, 1], 65.5, atol=1e-4)
    assert depth_rt[1, 2] == 0.0

    # 3. Static rig-level affine calibration recovery
    rng = np.random.default_rng(123)
    ds_list, dl_list = [], []
    for _ in range(4):
        ds = rng.uniform(3.0, 45.0, size=(64, 64)).astype(np.float32)
        dl = np.zeros_like(ds)
        m = rng.random((64, 64)) < 0.25
        dl[m] = 0.945 * ds[m] + 1.85 + rng.normal(0.0, 0.12, size=int(m.sum())).astype(np.float32)
        ds_list.append(ds)
        dl_list.append(dl)
    fit = fit_static_rig_affine(ds_list, dl_list)
    assert abs(fit["scale"] - 0.945) < 0.01
    assert abs(fit["bias_px"] - 1.85) < 0.15
    d_cal = apply_static_disparity_affine(
        np.array([[0.0, 10.0, 20.0]], dtype=np.float32), scale=fit["scale"], bias_px=fit["bias_px"]
    )
    assert d_cal[0, 0] == 0.0
    assert abs(d_cal[0, 1] - (fit["scale"] * 10.0 + fit["bias_px"])) < 1e-4

    # 4. RELLIS-3D filename timestamp parser
    assert abs(parse_timestamp_from_stem("frame000364-1581624689_150") - 1581624689.150) < 1e-6
    assert parse_timestamp_from_stem("no_timestamp_here") is None

    # 5. Indexed ROS 1 Bag v2.0 chunk-skipping reader & header stamp peeker
    def _pack_fields(kv: dict) -> bytes:
        chunks = []
        for k, v in kv.items():
            entry = k.encode("ascii") + b"=" + v
            chunks.append(struct.pack("<I", len(entry)) + entry)
        return b"".join(chunks)

    def _pack_record(header_kv: dict, data: bytes) -> bytes:
        h = _pack_fields(header_kv)
        return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data

    def _make_msg(sec: int, nsec: int, payload: bytes = b"abc") -> bytes:
        return struct.pack("<IIII", 1, sec, nsec, 3) + b"cam" + payload

    bag_path = tmp_path / "indexed.bag"
    # Placeholder bag header (fixed 4096 bytes like real ROS bags)
    magic = b"#ROSBAG V2.0\n"
    buf = bytearray(magic)
    hdr_pos = len(buf)
    placeholder_hdr = _pack_record(
        {
            "op": b"\x03",
            "index_pos": struct.pack("<Q", 0),
            "conn_count": struct.pack("<I", 1),
            "chunk_count": struct.pack("<I", 2),
        },
        b"\x20" * 128,
    )
    buf.extend(placeholder_hdr)

    conn_data = _pack_fields({"topic": b"/nerian/left/image_raw", "type": b"sensor_msgs/Image"})
    conn_rec = _pack_record(
        {"op": b"\x07", "conn": struct.pack("<I", 0), "topic": b"/nerian/left/image_raw"}, conn_data
    )

    chunk_metas = []
    for t_sec in (1000, 2000):
        cpos = len(buf)
        m_payload = _make_msg(t_sec, 250_000_000)
        sub_rec = _pack_record(
            {"op": b"\x02", "conn": struct.pack("<I", 0), "time": struct.pack("<II", t_sec, 300_000_000)},
            m_payload,
        )
        chunk_bytes = conn_rec + sub_rec
        chunk_rec = _pack_record(
            {"op": b"\x05", "compression": b"none", "size": struct.pack("<I", len(chunk_bytes))},
            chunk_bytes,
        )
        buf.extend(chunk_rec)
        chunk_metas.append((cpos, t_sec))

    index_pos = len(buf)
    buf.extend(conn_rec)
    for cpos, t_sec in chunk_metas:
        ci_rec = _pack_record(
            {
                "op": b"\x06",
                "ver": struct.pack("<I", 1),
                "chunk_pos": struct.pack("<Q", cpos),
                "start_time": struct.pack("<II", t_sec, 300_000_000),
                "end_time": struct.pack("<II", t_sec, 300_000_000),
                "count": struct.pack("<I", 1),
            },
            struct.pack("<II", 0, 1),
        )
        buf.extend(ci_rec)

    real_hdr = _pack_record(
        {
            "op": b"\x03",
            "index_pos": struct.pack("<Q", index_pos),
            "conn_count": struct.pack("<I", 1),
            "chunk_count": struct.pack("<I", 2),
        },
        b"\x20" * 128,
    )
    assert len(real_hdr) == len(placeholder_hdr)
    buf[hdr_pos : hdr_pos + len(real_hdr)] = real_hdr
    bag_path.write_bytes(bytes(buf))

    conns, chunks = read_ros1_bag_index(bag_path)
    assert len(conns) == 1 and len(chunks) == 2
    msgs = list(
        iter_ros1_bag_indexed(
            bag_path, topics=["/nerian/left/image_raw"], time_windows=[(1999.0, 2001.0)]
        )
    )
    assert len(msgs) == 1
    assert abs(peek_ros1_header_stamp(msgs[0].raw) - 2000.25) < 1e-6


