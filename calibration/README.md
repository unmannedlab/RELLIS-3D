# RELLIS-3D Multi-Sensor Calibration Recovery Toolkit

> **Current calibration: `2026-12-24c`.** This toolkit produced the calibration of 12/22/2026, and the numbers in this file describe that work. The calibration was since re-estimated from the five driving sequences, together with new Ouster scan poses (`2026-12-24b`), and the cameras were re-measured (`2026-12-24c`, one Basler transform per sequence); see the [release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/README.md) and the download links in the [main README](../README.md#calibration-download). The current depth maps (`2026-12-24c`) were rendered with the `2026-12-24c` calibration, the sensor clock offsets and motion correction from the `2026-12-24b` poses; `generate-depth` in this toolkit applies all of these (command 9 below, and [Reproducing the depth maps](#reproducing-the-depth-maps)). The depth maps of 12/22/2026 pair with the 12/22/2026 calibration.

Automated targetless and target-based calibration recovery for all sensors on the RELLIS-3D Clearpath Warthog platform:

- **Ouster OS1-64 ↔ Basler RGB (`pylon_camera_node`)**: Hybrid semantic-mask + semantic-boundary + 3D depth-edge to 2D image-edge alignment on $SE(3)$, with optional joint intrinsic refinement.
- **Velodyne VLP-32C ↔ Ouster OS1-64**: Multi-frame planarity-weighted, Cauchy-robust Point-to-Plane ICP on $SE(3)$ with automatic inversion detection.
- **Nerian Karmin2 Stereo (`nerian/left` ↔ `nerian/right` ↔ Ouster)**: Targetless epipolar Sampson-error refinement on $SO(3) \times S^2$, checkerboard stereo calibration, and SGBM 3D-to-LiDAR ICP registration.
- **IMUs (`VectorNav VN-300`, `Ouster IMU`, `Warthog IMU`) ↔ LiDAR / Multi-IMU**: Sub-millisecond time-offset recovery via angular-velocity cross-correlation, $SO(3)$ hand-eye calibration (Kabsch + Huber nonlinear polish), gyro bias estimation, and rigid-body lever-arm kinematics with observability reporting.
- **Joint Multi-Sensor Pose Graph**: Globally consistent $SE(3)$ loop-closure optimization exporting drop-in RELLIS-3D files (`transforms.yaml`, `vel2os1.yaml`, `calib.txt`, `camera_info.txt`, `nerian_camera_info.yaml`) and URDF `<joint>` XML.

## Important Existing Calibration Issues Caught by This Toolkit

1. **`vel2os1.yaml` inversion bug in `utils/lidar2img.ipynb`**:
   `vel2os1.yaml` already stores `T_os1_vel` (`t_z = -0.092 m`, since Ouster sits ~9 cm above Velodyne). Calling `get_mtx_from_yaml()` in `utils/lidar2img.ipynb` inverts it, flipping `t_z` to `+0.092 m` (an ~18.4 cm vertical error). `calibration.geometry.load_rellis_vel_to_os1()` loads `T_os1_vel` directly, and `calibrate_lidar_to_lidar()` automatically detects inverted initial transforms.
2. **Rough hand-measured URDF transforms**:
   `catkin_ws/src/platform_description/urdf/warthog.urdf.xacro` uses rough offsets (e.g., 15 cm X / 7 cm Z between Velodyne and Ouster vs. actual ~25 cm X / ~9 cm Z) and omits the Basler and Nerian camera links.
3. **Unstored Basler distortion coefficients**:
   `camera_info.txt` only stores `fx fy cx cy` while distortion `[-0.134313, -0.025905, 0.002181, 0.00084, 0]` was hardcoded inside `utils/lidar2img.ipynb`. This toolkit exports both `camera_info.txt` and full ROS `CameraInfo` YAML with distortion.

## Quick Start

```bash
# 1. Diagnose existing calibration on utils/example (or a full sequence like /path/to/Rellis-3D/00000)
python -m calibration diagnose \
  --data utils/example \
  --transforms utils/example/transforms.yaml \
  --vel2os1 utils/example/vel2os1.yaml \
  --camera-info utils/example/camera_info.txt \
  --out calibration_out/diagnose

# 2. Recover Velodyne <-> Ouster extrinsics (targetless ICP)
python -m calibration lidar2lidar \
  --data /path/to/Rellis-3D/00000 \
  --init utils/example/vel2os1.yaml \
  --max-frames 30 --stride 10 \
  --out calibration_out/lidar2lidar

# 3. Recover Ouster <-> Basler RGB extrinsics (hybrid semantic+edge, or --mode edge without labels)
python -m calibration lidar2cam \
  --data /path/to/Rellis-3D/00000 \
  --init utils/example/transforms.yaml \
  --camera-info utils/example/camera_info.txt \
  --mode hybrid --max-frames 25 --stride 10 \
  --out calibration_out/lidar2cam

# 4. Extract synchronized frames + IMU CSVs + TF from a RELLIS-3D ROS 1 .bag
python -m calibration extract-bag \
  --bag /path/to/00000_20210224.bag \
  --max-frames 100 --stride 5 \
  --out calibration_out/bag_00000

# 5. Refine Nerian stereo extrinsics without a checkerboard (or use --mode checkerboard on raw_data)
python -m calibration stereo \
  --left calibration_out/bag_00000/nerian_left \
  --right calibration_out/bag_00000/nerian_right \
  --init utils/nerian_camera_info.yaml \
  --mode targetless \
  --out calibration_out/stereo

# 6. Recover VectorNav / Ouster IMU <-> LiDAR extrinsics & time offset
python -m calibration imu \
  --poses /path/to/Rellis-3D/00000/poses.txt \
  --imu calibration_out/bag_00000/imu/vectornav_imu.csv \
  --out calibration_out/imu_vn300

# Or calibrate two IMUs directly (e.g., Ouster IMU <-> VectorNav VN-300):
python -m calibration imu \
  --imu calibration_out/bag_00000/imu/os1_imu.csv \
  --imu-b calibration_out/bag_00000/imu/vectornav_imu.csv \
  --out calibration_out/imu_os1_to_vn300

# 7. Run all stages + globally consistent SE(3) pose graph + URDF export
python -m calibration run-all \
  --data /path/to/Rellis-3D/00000 \
  --transforms utils/example/transforms.yaml \
  --vel2os1 utils/example/vel2os1.yaml \
  --camera-info utils/example/camera_info.txt \
  --out calibration_out/full

# 8. Multi-GPU stereo depth & Ouster-64 fused dense RGB-D generation (16-bit mm PNG),
#    as for the depth maps of 12/22/2026
python -m calibration generate-depth \
  --bag /path/to/20200213_trail_2.bag \
  --out depth_release/ \
  --seq 00000 \
  --nerian-yaml utils/nerian_camera_info.yaml \
  --bundle /path/to/calibration_bundle.yaml \
  --pylon-yaml utils/example/pylon_camera_info.yaml \
  --model bridgedepth \
  --products rectified,pure,fused,basler \
  --target-dir /path/to/Rellis-3D/00000/pylon_camera_node_label_id \
  --static-scale 0.931326 --static-bias 2.5584 \
  --target-slop 0.10 \
  --gpus 0,1 --cpu-workers 8

# 9. The same with calibration 2026-12-24c, sensor clock offsets and motion correction,
#    as for the depth maps of 2026-12-24c. The Basler lens, the Basler transform of the
#    sequence and the stereo constants come from the calibration file.
python -m calibration generate-depth \
  --bag /path/to/20200213_trail_2.bag \
  --out depth_release/ \
  --seq 00000 \
  --bundle /path/to/calib_20261224c.yaml \
  --poses /path/to/Rellis-3D/00000 \
  --products pure,fused,basler \
  --target-dir /path/to/Rellis-3D/00000/pylon_camera_node_label_id \
  --target-slop 0.10 \
  --gpus 0,1 --cpu-workers 8
```

## Stereo Depth & LiDAR-Stereo Fusion Pipeline

`calibration/stereo_fusion.py` and `calibration/depth_pipeline.py` provide an end-to-end multi-GPU pipeline (`python -m calibration generate-depth`) that extracts hardware-timestamp-synchronized (`std_msgs/Header.stamp`) Nerian Karmin2 stereo pairs and Ouster OS1-64 point clouds directly from RELLIS-3D ROS 1 bags using chunk-indexed seeking (`calibration/rosbag_reader.py`) and exports lossless **16-bit millimeter PNG depth maps** (`uint16 = round(depth_m * 1000)`, `0 = invalid`, valid range `0.5 m`–`65.5 m`):

- **`nerian_left/` & `nerian_right/` (`800×592`)**: Rectified stereo pairs (`f = 670.57 px`, `B = 0.250 m`, `fB = 167.59 px·m`).
- **`stereo_depth_pure/` (`800×592` uint16 PNG)**: Pure neural stereo depth (`BridgeDepth` ONNX) with static rig-level disparity calibration (`d' = 0.931326 * d + 2.5584 px`, correcting ~0.15° horizontal convergence and indoor-to-outdoor focus/scale drift with **zero per-frame LiDAR leakage**; verified via 5-fold leave-one-sequence-out CV across `00000`–`00004`: MAE `2.588 m → 1.246 m`, median `0.398 m → 0.224 m`).
- **`depth_fused_os1_stereo/` (`800×592` uint16 PNG)**: Full 64-beam Ouster OS1-64 + neural stereo Edge-Weighted Screened Poisson Disparity Fusion with asymmetric parallax-occlusion filtering (`12.4 cm` median error on 32-ring zero-leakage holdout; `5.4–15.3 cm` median agreement with full 64-beam Ouster).
- **`pylon_camera_node_depth/` (`1920×1200` uint16 PNG)**: Dense fused metric depth warped via 3D back-projection + z-buffered angular-ratio splatting into the Basler RGB frame, aligned pixel-for-pixel with RELLIS-3D's 2D semantic annotations (`5.9–14.2 cm` median agreement with direct Ouster→Basler projection, `94%–99%` dense fill).

```python
import cv2, numpy as np
depth_mm = cv2.imread("Rellis-3D/00000/pylon_camera_node_depth/frame000364-1581624689_150.png", cv2.IMREAD_UNCHANGED)
depth_m = depth_mm.astype(np.float32) / 1000.0  # 0.0 = invalid
```

The figures in the list above describe the maps of 12/22/2026. For the `2026-12-24c` maps see the [depth release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/README.md).

### Clock offsets and motion correction

The Ouster sweeps for 100 ms, the stereo pair and the Basler camera expose at other moments, the camera stamps are 1.5 ms early, and the vehicle moves in between. With `--poses` (`calibration/motion.py`):

- every Ouster point is moved into the Ouster frame at the stereo exposure, using its own time (field `t` of the cloud);
- the fused depth is moved from the stereo exposure to the Basler exposure before it is projected into the Basler image;
- the clock offsets are taken from the `clock` block of the calibration file (`2026-12-24b` or later).

`--poses` takes the scan poses of the sequence: `poses.txt`, or the sequence folder of the [`2026-12-24b` pose release](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_lidar_poses_20261224b.zip) (`T_world_os1`, one row per scan), with the time of every row in `times.txt` (`--pose-times`). Between two poses the position follows a cubic spline; the rotation follows the Ouster gyro (`/os1_cloud_node/imu`, read from the bag) and is pinned to the poses. Without `--poses` nothing is moved, as for the maps of 12/22/2026.

The trajectory behind the pose release is also available at its own knots in full precision: [`Rellis_3D_lidar_pose_knots_20261224b.zip`](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_lidar_pose_knots_20261224b.zip), with `poses_knots.txt` and `times_knots.txt` per sequence. Pass both files (`--poses .../poses_knots.txt --pose-times .../times_knots.txt`). These poses are in the east-north-up frame of the sequence, not in the world frame of `poses.txt`; motion correction uses pose differences only, so either frame works.

Three more things come from the calibration file when it holds them (`2026-12-24c`), so a command needs only `--bundle`:

| From the calibration file | Used unless |
|---|---|
| Basler transform of the sequence (`transforms_T_anchor_sensor_by_sequence`), chosen by `--seq` or by the bag name | the file holds one transform only |
| Basler lens (`cameras.pylon_camera`) | `--pylon-yaml` is given |
| Stereo constants `d' = a * d + b` (`stereo.static_rig_disparity_affine`) | `--static-scale` / `--static-bias` are given, or `--model` is not the model they were fitted for |

### Reproducing the depth maps

| Maps | Command | Result on test frames |
|---|---|---|
| 12/22/2026 | 8, with `calibration_bundle.yaml` of 12/22/2026 | byte-identical files (30 frames of `00000`) |
| `2026-12-24c`, all three products | 9, with the trajectory knots as `--poses` and `--pose-times` | byte-identical files (150 frames, 30 per sequence) |
| `2026-12-24c`, stereo-only | 9, with the pose release | byte-identical files (same 150 frames) |
| `2026-12-24c`, fused and Basler view | 9, with the pose release | 65 % of pixels equal, 90 % within 5 mm, 4 % off by more than 1 cm (same 150 frames) |

The `2026-12-24c` maps were rendered from the trajectory itself, which has one knot per scan. The pose release holds that trajectory sampled at the scan stamps with 8 decimals. Rebuilt from those samples it differs by about 0.01 px in the images (up to 0.15 px, and 1 px in the last frame of `00001`, which ends 0.1 s after the last pose). A LiDAR point that lands on the neighbouring pixel changes the fused depth around it by millimetres. With the knot files the command gives byte-identical files.

`--target-slop 0.10` is needed for both releases: one annotated frame has its stereo pair 81 ms away. A sequence takes 2.5 to 4 minutes longer with `--poses`, the time to read the gyro and the Basler stamps from the bag.
