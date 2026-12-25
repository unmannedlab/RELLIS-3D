<h1>RELLIS-3D: A Multi-modal Dataset for Off-Road Robotics</h1>
<p align="center">
<a href="https://www.tamu.edu/"><img src="images/tamu_logo.png" alt="Texas A&M University" height="90px" width="450px"></a>&emsp;&emsp;&emsp;&emsp;<a href="https://www.arl.army.mil/"><img src="images/arl_logo.png" alt="The DEVCOM Army Research Laboratory" height="90px" width="270px"></a></p>
<p align="center">
Peng Jiang<sup>1</sup>, Philip Osteen<sup>2</sup>, Maggie Wigness<sup>2</sup> and Srikanth Saripalli<sup>1</sup><br>
1. <a href="https://www.tamu.edu/">Texas A&M University; </a>&emsp;2. <a href="https://www.arl.army.mil/">CCDC Army Research Laboratory</a><br>
<a href="https://unmannedlab.github.io/research/RELLIS-3D">[Website]</a> <a href="https://arxiv.org/abs/2011.12954">[Paper]</a> <a href="https://github.com/unmannedlab/RELLIS-3D">[Github]</a> 
</p>

## Updates
* 11/26/2020 v1.0 release
* 02/25/2021 improve camera and lidar calibration parameter
* 03/04/2021 update ROS bag with new tf (v1.1 release)
* 06/14/2021 fix missing labels of point cloud and fix wrong poses
* 01/24/2022 add Velodyne point clouds in kitti format and labels transfered from Ouster
* 12/22/2026 recover and validate multi-sensor calibration (camera intrinsics, Ouster↔Basler, Velodyne↔Ouster, Nerian stereo, IMU, GPS/VN-300), add `calibration/` recovery toolkit, and fix `vel2os1.yaml` inversion bug in `utils/lidar2img.ipynb`
* 12/22/2026 release Stereo Depth & Ouster-64 Fused Dense RGB-D dataset (`6,234` unique frames aligned 1:1 with all 2D-annotated Basler RGB images & labels) plus multi-GPU `python -m calibration generate-depth` pipeline
* 12/24/2026 release calibration and Ouster scan poses `2026-12-24b`, re-estimated from the five driving sequences: Basler reprojection error 3.9–4.8 px → 2.5–3.7 px, mismatch of the poses where a place is seen again 14–20 cm → 1.5–3 cm, poses tied to gravity and delivered with timestamps ([release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/README.md))
* 12/24/2026 release calibration `2026-12-24c` and the depth maps re-rendered with it: the stereo pair and the Basler camera sit about 4 cm higher against the Ouster, the Basler lens is new, and the Basler orientation is given per sequence. Ouster points land within 0.2 px of hand-annotated object outlines in the Basler image on average (`2026-12-24b`: 3.2 px too high, 9–13 px off at 6–10 m). The scan poses stay `2026-12-24b` ([calibration notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/README.md), [depth notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/README.md)). [rellis3d-devkit](https://github.com/unmannedlab/rellis3d-devkit) loads this calibration by default
## Overview
Semantic scene understanding is crucial for robust and safe autonomous navigation, particularly so in off-road environments. Recent deep learning advances for 3D semantic segmentation rely heavily on large sets of training data; however, existing autonomy datasets represent urban environments or lack multimodal off-road data. We fill this gap with RELLIS-3D, a multimodal dataset collected in an off-road environment containing annotations for **13,556 LiDAR scans** and **6,235 images**. The data was collected on the Rellis Campus of Texas A\&M University and presents challenges to existing algorithms related to class imbalance and environmental topography. Additionally, we evaluate the current state of the art deep learning semantic segmentation models on this dataset. Experimental results show that RELLIS-3D presents challenges for algorithms designed for segmentation in urban environments. Except for the annotated data, the dataset also provides full-stack sensor data in ROS bag format, including **RGB camera images**, **LiDAR point clouds**, **a pair of stereo images**, **high-precision GPS measurement**, and **IMU data**. This novel dataset provides the resources needed by researchers to develop more advanced algorithms and investigate new research directions to enhance autonomous navigation in off-road environments.

![LiDAR Scans Statics](./images/data_example.png)

### Recording Platform
* [Clearpath Robobtics Warthog](https://clearpathrobotics.com/warthog-unmanned-ground-vehicle-robot/)

### Sensor Setup
* 64 channels Lidar: [Ouster OS1](https://ouster.com/products/os1-lidar-sensor)
* 32 Channels Lidar: [Velodyne Ultra Puck](https://velodynelidar.com/vlp-32c.html)
* 3D Stereo Camera: [Nerian Karmin2](https://nerian.com/products/karmin2-3d-stereo-camera/) + [Nerian SceneScan](https://nerian.com/products/scenescan-stereo-vision/) [(Sensor Configuration)](https://nerian.com/support/calculator/?1,10,0,6,2,1600,1200,1,1,1,800,592,1,6,2,0,61.4,0,0,1,1,0,5,0,0,0,0.66,0,1,25,1,0,1,256,0.25,256,4.0,5.0,0,1.5,1,#results)
* RGB Camera: [Basler acA1920-50gc](https://www.baslerweb.com/en/products/cameras/area-scan-cameras/ace/aca1920-50gc/) + [Edmund Optics 16mm/F1.8 86-571](https://www.edmundoptics.com/p/16mm-focal-length-hp-series-fixed-focal-length-lens/28990/)
* Inertial Navigation System (GPS/IMU): [Vectornav VN-300 Dual Antenna GNSS/INS](https://www.vectornav.com/products/vn-300)

![Sensor Setup Illustration](./images/sensor_setup.png)


## Folder structure

<pre>
Rellis-3D
├── pt_test.lst
├── pt_val.lst
├── pt_train.lst
├── pt_test.lst
├── pt_train.lst
├── pt_val.lst
├── 00000
      ├── os1_cloud_node_kitti_bin/             -- directory containing ".bin" files with Ouster 64-Channels point clouds.   
      ├── os1_cloud_node_semantickitti_label_id/     -- containing, ".label" files for Ouster Lidar point cloud with  manually labelled semantics label
      ├── vel_cloud_node_kitti_bin/             -- directory containing ".bin" files with Velodyne 32-Channels point clouds.   
      ├── vel_cloud_node_semantickitti_label_id/     -- containing, ".label" files for Velodyne Lidar point cloud transfered from Ouster point cloud.
      ├── pylon_camera_node/    -- directory containing ".jpg" files from the Basler color camera.  
      ├── pylon_camera_node_label_color/ -- color image labels
      ├── pylon_camera_node_label_id/ -- id image labels
      ├── pylon_camera_node_depth/ -- (optional depth release 2026-12-24c) 1920x1200 uint16 mm dense RGB-D aligned with Basler RGB & 2D labels
      ├── depth_fused_os1_stereo/ -- (optional depth release 2026-12-24c) 800x592 uint16 mm Ouster OS1-64 + BridgeDepth fused metric depth
      ├── stereo_depth_pure/ -- (optional depth release 2026-12-24c) 800x592 uint16 mm pure static-calibrated BridgeDepth (zero per-frame LiDAR)
      ├── nerian_left/ & nerian_right/ -- (optional, unchanged since the 2026-12-22 depth release) 800x592 rectified stereo RGB pairs
      ├── calib.txt             -- calibration of Ouster/Velodyne vs. camera. needed for projection of point cloud into camera.  
      ├── poses.txt             -- file containing the poses of every scan.
      └── times.txt, poses_mid.txt, poses_image.txt -- (2026-12-24b scan poses) time of every pose, pose at mid-sweep, Ouster pose at every Basler image
</pre>

## Download Link on BaiDu Pan:
链接: https://pan.baidu.com/s/1akqSm7mpIMyUJhn_qwg3-w?pwd=4gk3 提取码: 4gk3 复制这段内容后打开百度网盘手机App，操作更方便哦

## Annotated Data:
### Ontology:
With the goal of providing multi-modal data to enhance autonomous off-road navigation, we defined an ontology of object and terrain classes, which largely derives from [the RUGD dataset](http://rugd.vision/) but also includes unique terrain and object classes not present in RUGD. Specifically, sequences from this dataset includes classes such as mud, man-made barriers, and rubble piles. Additionally, this dataset provides a finer-grained class structure for water sources, i.e., puddle and deep water, as these two classes present different traversability scenarios for most robotic platforms. Overall, 20 classes (including void class) are present in the data.

**Ontology Definition** ([Download 18KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_ontology.zip))

### Images Statics:

![Images Statics](./images/img_dist.png)

<span style="color:red"> Note: All files are hosted on [Hugging Face](https://huggingface.co/buckets/maskjp/RELLIS3D). If you can't access a file, please email maskjp@tamu.edu with the title "RELLIS-3D Access Request".</span>


### Image Download: 

**Image with Annotation Examples** ([Download 3MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_image_examples.zip))

**Full Images** ([Download 11GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_pylon_camera_node.zip))

**Full Image Annotations Color Format** ([Download 119MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_pylon_camera_node_label_color.zip))

**Full Image Annotations ID Format** ([Download 94MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_pylon_camera_node_label_id.zip))

**Image Split File** ([44KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_image_split.zip))

### Stereo Depth & Dense RGB-D Download (Added 12/22/2026, re-rendered 12/24/2026):

Dense metric depth maps (lossless 16-bit millimeter PNG, `uint16 = round(depth_m * 1000)`, `0 = invalid`, valid range `0.5 m`–`65.5 m`) and rectified Nerian Karmin2 stereo pairs aligned **1:1** with all **6,234** unique 2D-annotated Basler RGB frames across sequences `00000`–`00004` (`BridgeDepth` + full 64-beam Ouster OS1-64 Screened Poisson Disparity Fusion, hardware `header.stamp` synchronized). The current maps are depth release `2026-12-24c`, rendered with calibration `2026-12-24c` ([release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/README.md)); they replace the maps of 12/22/2026, which stay available below:

![RELLIS-3D Stereo Depth & Dense RGB-D Overview](./images/stereo_depth_overview.jpg)

![Basler RGB-D Pixel-Alignment Verification](./images/basler_rgbd_alignment.jpg)

The two figures above were made with the maps of 12/22/2026. The figure below compares the two releases: yellow lines are the depth edges of the Basler-view map over the Basler image.

![Depth edges of the 2026-12-22 and 2026-12-24c maps over the Basler image](./images/depth_alignment_20261224c.jpg)

| Product | Resolution | Frames | Against Ouster OS1-64 (1.5–40 m), per sequence | Download |
|---------|------------|--------|--------------------------------------|----------|
| **Basler-Aligned Dense RGB-D (`pylon_camera_node_depth`)** | `1920×1200` | 6,234 | **7.1–14.2 cm** median difference, 95–99% dense fill, pixel-aligned with Basler RGB & 2D labels | [Download 3.0GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_pylon_camera_node_depth_20261224c.zip) |
| **Ouster OS1-64 + Stereo Fused (`depth_fused_os1_stereo`)** | `800×592` | 6,234 | **5.8–14.6 cm** median difference | [Download 3.2GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_depth_fused_os1_stereo_20261224c.zip) |
| **Pure Neural Stereo (`stereo_depth_pure`)** | `800×592` | 6,234 | **9.9–23.8 cm** median / **0.88–1.57 m** MAE (static rig-calibrated `BridgeDepth`, **zero per-frame LiDAR leakage**) | [Download 3.2GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_stereo_depth_pure_20261224c.zip) |
| **Rectified Nerian Stereo (`nerian_left` / `nerian_right`)** | `800×592` | 6,234 pairs | Rectified RGB pairs + `nerian_camera_info.yaml` + per-sequence sync manifests, unchanged since 12/22/2026 | [Download 9.0GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_nerian_rectified_stereo_20261222.zip) |

The Basler-aligned and fused maps use the Ouster points as input, so their difference to the same LiDAR shows consistency, not independent accuracy. Content farther than about 45 m is rendered too near. Back-project a map with the calibration it was rendered with; the depth archives carry it as `Rellis-3D/calibration_bundle.yaml`.

**Previous depth release (12/22/2026, pairs with the 12/22/2026 calibration)**: [Basler-aligned 3.5GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_pylon_camera_node_depth_20261222.zip) | [Fused 3.2GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_depth_fused_os1_stereo_20261222.zip) | [Pure stereo 3.2GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/Rellis_3D_stereo_depth_pure_20261222.zip) | [Verification report `REPORT.md`](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/REPORT.md)

**Release Notes & Metadata**: [Read `README.md`](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/README.md) | [Browse `depth/` on Hugging Face](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/depth) | Reproduction CLI: `python -m calibration generate-depth` (see [calibration/README.md](./calibration/README.md)). The `2026-12-24c` maps also apply the sensor clock offsets and move the LiDAR points and the fused depth to the camera exposure times with the `2026-12-24b` poses; the CLI does this with `--poses`. With the [trajectory knots](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_lidar_pose_knots_20261224b.zip) all three products come out byte-identical on the test frames; with the pose release the stereo-only maps do, and the other two agree within 5 mm in 90 % of pixels (see [Reproducing the depth maps](./calibration/README.md#reproducing-the-depth-maps)).

```python
import cv2, numpy as np
depth_mm = cv2.imread("Rellis-3D/00000/pylon_camera_node_depth/frame000364-1581624689_150.png", cv2.IMREAD_UNCHANGED)
depth_m = depth_mm.astype(np.float32) / 1000.0  # 0.0 == invalid
```

### LiDAR Scans Statics:

![LiDAR Scans Statics](./images/pt_dist.png)

### LiDAR Download: 

**Ouster LiDAR with Annotation Examples** ([Download 24MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_lidar_example.zip)) 

**Ouster LiDAR with Color Annotation PLY Format** ([Download 26GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_os1_cloud_node_color_ply.zip))

The header of the PLY file is described as followed:
```
element vertex
property float x
property float y
property float z
property float intensity
property uint t
property ushort reflectivity
property uchar ring
property ushort noise
property uint range
property uchar label
property uchar red
property uchar green
property uchar blue
```
To visualize the color of the ply file, please use [CloudCompare](https://www.danielgm.net/cc/) or [Open3D](http://www.open3d.org/). Meshlab has problem to visualize the color.


**Ouster LiDAR SemanticKITTI Format** ([Download 14GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_os1_cloud_node_kitti_bin.zip))

To visualize the datasets using the SemanticKITTI tools, please use this fork: [https://github.com/unmannedlab/point_labeler](https://github.com/unmannedlab/point_labeler)

**Ouster LiDAR Annotation SemanticKITTI Format** ([Download 174MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_os1_cloud_node_semantickitti_label_id_20210614.zip))

**Ouster LiDAR Scan Poses files (Updated 12/24/2026)** ([Download 2.6MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_lidar_poses_20261224b.zip)) | ([Previous 20210614](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_lidar_poses_20210614.zip))

The new `poses.txt` replaces the earlier file row for row and comes with `times.txt`, `poses_mid.txt` and `poses_image.txt`; see the [release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/README.md).

**Ouster LiDAR Split File** ([75KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_lidar_split.zip)) 


**Velodyne LiDAR SemanticKITTI Format** ([Download 5.58GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_vel_cloud_node_kitti_bin.zip))


**Velodyne LiDAR Annotation SemanticKITTI Format** ([Download 143.6MB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_vel_cloud_node_semantickitti_label_id.zip))

### Calibration Download: 
The current calibration is `2026-12-24c` ([release notes](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/README.md)). It changes the cameras of `2026-12-24b` and nothing else, and gives the Basler-to-LiDAR transform per sequence. Use the files of one date together: the Basler intrinsics and the Basler-to-LiDAR transform compensate for each other. The stereo depth and RGB-D maps above were rendered with `2026-12-24c`, those of 12/22/2026 with the 12/22/2026 calibration; back-project a map with the calibration it was rendered with.

**Camera Intrinsic (Updated 12/24/2026)** ([Download 3KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam_intrinsic_20261224c.zip)) | ([2026-12-24b](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam_intrinsic_20261224b.zip)) | ([12/22/2026](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam_intrinsic_20261222.zip)) | ([Archived v1.0](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/archive/Rellis_3D_cam_intrinsic.zip))

**Basler Camera to Ouster LiDAR (Updated 12/24/2026)** ([Download 1KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam2lidar_20261224c.zip)) | ([2026-12-24b](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam2lidar_20261224b.zip)) | ([12/22/2026](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_cam2lidar_20261222.zip)) | ([Archived 20210224](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/archive/Rellis_3D_cam2lidar_20210224.zip))

**Velodyne LiDAR to Ouster LiDAR (Updated 12/24/2026)** ([Download 1KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3d_Velodyne2Oster_20261224c.zip)) | ([2026-12-24b](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3d_Velodyne2Oster_20261224b.zip)) | ([12/22/2026](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3d_Velodyne2Oster_20261222.zip)) | ([Archived](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/archive/Rellis_3d_Velodyne2Oster.zip))

**Stereo Calibration (Updated 12/24/2026)** ([Download 3KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/RELLIS3D_stereo_calibration_20261224c.zip)) | ([2026-12-24b](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/RELLIS3D_stereo_calibration_20261224b.zip)) | ([12/22/2026](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/RELLIS3D_stereo_calibration_20261222.zip)) | ([Archived](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/archive/RELLIS3D_stereo_calibration.zip))

**Complete Multi-Sensor Calibration Bundle (Cameras, LiDARs, Stereo, IMUs, GPS Point, Clock Offsets & URDF, 12/24/2026)** ([Download 19KB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_multi_sensor_calibration_20261224c.zip)) | ([2026-12-24b](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_multi_sensor_calibration_20261224b.zip)) | ([12/22/2026](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/calibration/Rellis_3D_multi_sensor_calibration_20261222.zip))

**Archived Previous Calibration Files** ([Browse Archive](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/calibration/archive))

**Calibration Recovery & Verification Toolkit**: See [calibration/README.md](./calibration/README.md)

**Calibration Raw Data** ([Download 774MB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/calibration/raw_data))

## Benchmarks

### Image Semantic Segmenation 
models | sky | grass |tr ee | bush | concrete | mud | person | puddle | rubble | barrier | log | fence | vehicle | object | pole | water | asphalt | building | mean
-------| ----| ------|------|------|----------|-----| -------| -------|--------|---------|-----|-------| --------| -------|------|-------|---------|----------| ----
[HRNet+OCR](https://github.com/HRNet/HRNet-Semantic-Segmentation/tree/HRNet-OCR) | 96.94 | 90.20 | 80.53 | 76.76 | 84.22 | 43.29 | 89.48 | 73.94 | 62.03 | 54.86 | 0.00 | 39.52 | 41.54 | 46.44 | 9.51 | 0.72 | 33.25 | 4.60  | 48.83
[GSCNN](https://github.com/nv-tlabs/GSCNN) | 97.02 | 84.95 | 78.52 | 70.33 | 83.82 | 45.52 | 90.31 | 71.49 | 66.03 | 55.12 | 2.92 | 41.86 | 46.51 | 54.64 | 6.90 | 0.94 | 44.18 | 11.47  | 50.13

[![Image Semantic Segmenation Video](https://img.youtube.com/vi/vr3g6lCTKRM/0.jpg)](https://www.youtube.com/watch?v=vr3g6lCTKRM)

### LiDAR Semantic Segmenation
models | sky | grass |tr ee | bush | concrete | mud | person | puddle | rubble | barrier | log | fence | vehicle | object | pole | water | asphalt | building | mean
-------| ----| ------|------|------|----------|-----| -------| -------|--------|---------|-----|-------| --------| -------|------|-------|---------|----------| ----
[SalsaNext](https://github.com/Halmstad-University/SalsaNext) | - |  64.74 | 79.04 | 72.90 | 75.27 | 9.58 | 83.17 | 23.20 | 5.01 | 75.89 | 18.76 | 16.13| 23.12 | -  | 56.26 | 0.00 | - | -   | 40.20 
[KPConv](https://github.com/HuguesTHOMAS/KPConv) | - | 56.41 | 49.25 | 58.45 | 33.91 | 0.00 | 81.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 | - | 0.00 | 0.00 | - | -   | 18.64

[![LiDAR Semantic Segmenation Video](https://img.youtube.com/vi/wkm8UiVNGao/0.jpg)](https://www.youtube.com/watch?v=wkm8UiVNGao)

### Benchmark Reproduction

To reproduce the results, please refer to [here](./benchmarks/README.md)

## ROS Bag Raw Data

Data included in raw ROS bagfiles:

Topic Name | Message Tpye | Message Descriptison
------------ | ------------- | ---------------------------------
/img_node/intensity_image | sensor_msgs/Image | Intensity image generated by ouster Lidar
/img_node/noise_image | sensor_msgs/Image | Noise image generated by ouster Lidar
/img_node/range_image | sensor_msgs/Image | Range image generated by ouster Lidar
/imu/data | sensor_msgs/Imu | Filtered imu data from embeded imu of Warthog
/imu/data_raw | sensor_msgs/Imu |  Raw imu data from embeded imu of Warthog
/imu/mag | sensor_msgs/MagneticField | Raw magnetic field data from embeded imu of Warthog
/left_drive/status/battery_current | std_msgs/Float64 | 
/left_drive/status/battery_voltage | std_msgs/Float64 |
/mcu/status | warthog_msgs/Status |
/nerian/left/camera_info | sensor_msgs/CameraInfo | 
/nerian/left/image_raw | sensor_msgs/Image | Left image from Nerian Karmin2 
/nerian/right/camera_info | sensor_msgs/CameraInfo | 
/nerian/right/image_raw  | sensor_msgs/Image | Right image from Nerian Karmin2 
/odometry/filtered | nav_msgs/Odometry | A filtered local-ization estimate based on wheel odometry (en-coders) and integrated IMU from Warthog
/os1_cloud_node/imu | sensor_msgs/Imu | Raw imu data from embeded imu of Ouster Lidar
/os1_cloud_node/points | sensor_msgs/PointCloud2 | Point cloud data from Ouster Lidar
/os1_node/imu_packets | ouster_ros/PacketMsg | Raw imu data from Ouster Lidar
/os1_node/lidar_packets | ouster_ros/PacketMsg | Raw lidar data from Ouster Lidar
/pylon_camera_node/camera_info | sensor_msgs/CameraInfo | 
/pylon_camera_node/image_raw | sensor_msgs/Image |
/right_drive/status/battery_current | std_msgs/Float64 | 
/right_drive/status/battery_voltage | std_msgs/Float64 |
/tf | tf2_msgs/TFMessage |
/tf_static  | tf2_msgs/TFMessage
/vectornav/GPS | sensor_msgs/NavSatFix | INS data from VectorNav-VN300
/vectornav/IMU | sensor_msgs/Imu | Imu data from VectorNav-VN300
/vectornav/Mag | sensor_msgs/MagneticField | Raw magnetic field data from VectorNav-VN300
/vectornav/Odom | nav_msgs/Odometry | Odometry from VectorNav-VN300
/vectornav/Pres | sensor_msgs/FluidPressure |
/vectornav/Temp | sensor_msgs/Temperature |
/velodyne_points | sensor_msgs/PointCloud2 | PointCloud produced by the Velodyne Lidar
/warthog_velocity_controller/cmd_vel | geometry_msgs/Twist |
/warthog_velocity_controller/odom | nav_msgs/Odometry |
### ROS Bag Download

The following are the links for the ROS Bag files. 
* Synced data (60 seconds example [2 GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_synced.bag.zip)): includes  synced */os1_cloud_node/points*, */pylon_camera_node/camera_info* and */pylon_camera_node/image_raw*
* Full-stack Merged data:(60 seconds example [4.2 GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_merged.bag.zip)): includes all data in above table and extrinsic calibration info data embedded in the tf tree.
* Full-stack Split Raw data:(60 seconds example [4.3 GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_raw.bag.zip)): is orignal data recorded by ```rosbag record``` command. 

**Sequence 00000**: Synced data: ([12GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00000/00000_synced_20210224.zip)) Full-stack Merged data: ([23GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00000/00000_20210224.zip)) Full-stack Split Raw data: ([29GB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/bags/00000/00000_raw_data))

[![Sequence 00000 Video](https://img.youtube.com/vi/Qc7IepWGKr8/0.jpg)](https://www.youtube.com/watch?v=Qc7IepWGKr8)

**Sequence 00001**: Synced data: ([8GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00001/00001_synced_20210224.zip)) Full-stack Merged data: ([16GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00001/00001_20210224.zip)) Full-stack Split Raw data: ([22GB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/bags/00001/00001_raw_data))

[![Sequence 00001 Video](https://img.youtube.com/vi/nO5JADjDWQ0/0.jpg)](https://www.youtube.com/watch?v=nO5JADjDWQ0)

**Sequence 00002**: Synced data: ([14GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00002/00002_synced_20210224.zip)) Full-stack Merged data: ([28GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00002/00002_20210224.zip)) Full-stack Split Raw data: ([37GB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/bags/00002/00002_raw_data))

[![Sequence 00002 Video](https://img.youtube.com/vi/aXaOmzjHmNE/0.jpg)](https://www.youtube.com/watch?v=aXaOmzjHmNE)

**Sequence 00003**:Synced data: ([8GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00003/00003_synced_20210224.zip)) Full-stack Merged data: ([15GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00003/00003_20210224.zip)) Full-stack Split Raw data: ([19GB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/bags/00003/00003_raw_data))


[![Sequence 00003 Video](https://img.youtube.com/vi/Kjo3tGDSbtU/0.jpg)](https://www.youtube.com/watch?v=Kjo3tGDSbtU)

**Sequence 00004**:Synced data: ([7GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00004/00004_synced_20210224.zip)) Full-stack Merged data: ([14GB](https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/00004/00004_20210224.zip)) Full-stack Split Raw data: ([17GB](https://huggingface.co/buckets/maskjp/RELLIS3D/tree/bags/00004/00004_raw_data))


[![Sequence 00004 Video](https://img.youtube.com/vi/lLLYTI4TCD4/0.jpg)](https://www.youtube.com/watch?v=lLLYTI4TCD4)

### ROS Environment Installment
The ROS workspace includes a plaftform description package which can provide rough tf tree for running the rosbag.

To run cartographer on RELLIS-3D please refer to [here](https://github.com/unmannedlab/cartographer)

![Warthog in RVIZ](images/platform_ros.png)


## Full Data Download:
[Download on Hugging Face](https://huggingface.co/buckets/maskjp/RELLIS3D)

## Citation
```
@misc{jiang2020rellis3d,
      title={RELLIS-3D Dataset: Data, Benchmarks and Analysis}, 
      author={Peng Jiang and Philip Osteen and Maggie Wigness and Srikanth Saripalli},
      year={2020},
      eprint={2011.12954},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

## Collaborator
<a href="https://www.arl.army.mil/"><img src="images/arl_logo.png" alt="The DEVCOM Army Research Laboratory" height="90px" width="270px"></a>

## License
All datasets and code on this page are copyright by us and published under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License. 


## Related Work

[SemanticUSL: A Dataset for Semantic Segmentation Domain Adatpation](https://unmannedlab.github.io/research/SemanticUSL)

[LiDARNet: A Boundary-Aware Domain Adaptation Model for Lidar Point Cloud Semantic Segmentation](https://unmannedlab.github.io/research/LiDARNet)

[A RUGD Dataset for Autonomous Navigation and Visual Perception inUnstructured Outdoor Environments](http://rugd.vision/)
