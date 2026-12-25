---
layout: default
title: Devkit
permalink: /devkit/
description: rellis3d-devkit, the official Python package and command line for RELLIS-3D.
---

<section class="page-hero">
  <div class="wrap page-hero__grid page-hero__grid--code">
    <div>
      <p class="eyebrow">rellis3d-devkit</p>
      <h1>From download to benchmark score in Python.</h1>
      <p>The official toolkit reads the dataset, applies the current calibration and scores predictions. It does not need a ROS installation, and the code is Apache-2.0.</p>
      <div class="button-row">
        <a class="button" href="https://github.com/{{ site.devkit.repository }}">View on GitHub</a>
        <a class="button button--quiet" href="https://github.com/{{ site.devkit.repository }}/issues">Report a problem</a>
      </div>
    </div>
    <div class="card citation-card">
<pre>pip install git+https://github.com/{{ site.devkit.repository }}.git

rellis3d-devkit info
rellis3d-devkit download --task example \
    --out ~/rellis3d_dataset</pre>
    </div>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Download</p><h2>Pick a task, get the right files.</h2></div>
      <p>Each preset fetches the images, scans, labels, splits and calibration that the task needs. Add <code>--package</code> to choose single files instead.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Preset</th><th>For</th><th>Download</th></tr></thead>
        <tbody>
          <tr><td>example</td><td>A quick look at a few labeled images and scans</td><td>29 MB</td></tr>
          <tr><td>rgb-seg</td><td>Image segmentation</td><td>11.7 GB</td></tr>
          <tr><td>rgbd-seg</td><td>Image segmentation with aligned depth</td><td>14.9 GB</td></tr>
          <tr><td>lidar-seg</td><td>Ouster point cloud segmentation</td><td>15.2 GB</td></tr>
          <tr><td>vel-seg</td><td>Velodyne point cloud segmentation</td><td>6.1 GB</td></tr>
          <tr><td>stereo-depth</td><td>Stereo and depth estimation</td><td>19.7 GB</td></tr>
          <tr><td>odometry</td><td>Odometry and mapping</td><td>15.0 GB</td></tr>
          <tr><td>calibrations</td><td>Calibration files only</td><td>37 KB</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap split split--code">
    <div>
      <p class="eyebrow">Python</p>
      <h2>Synchronized frames with calibration.</h2>
      <p class="lead">Iterate over a sequence and ask for the data you need. This example needs the <code>rgbd-seg</code> preset.</p>
      <p>The devkit converts label IDs for training, looks up the transform between any two sensors, and turns depth maps into points in the frame you choose. PyTorch dataset classes are available with the <code>torch</code> extra.</p>
      <p><code>seq.calib</code> is the current calibration of that sequence. <code>seq.released_depth_calib</code> is the calibration the depth maps on disk were rendered with, read from the unpacked depth archives.</p>
    </div>
    <div class="card citation-card">
<pre>from rellis3d_devkit import Ontology, RellisSequence

ontology = Ontology.load()
seq = RellisSequence("00000", root="~/rellis3d_dataset")
# The calibration the depth maps were rendered with
calib = seq.released_depth_calib

needed = ("rgb", "label_2d", "depth_basler")
for frame in seq.iter_frames(require=needed, stride=5):
    mask = ontology.raw_to_contiguous(frame.label_2d)
    points, u, v = calib.backproject_basler_depth(
        frame.depth_basler, target_frame="os1_lidar")</pre>
    </div>
  </div>
</section>

<section class="section" id="evaluate">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Evaluation</p><h2>Score predictions on the official splits.</h2></div>
      <p>Arrange predictions like the ground truth, for example <code>preds_2d/00000/pylon_camera_node_label_id/&lt;frame&gt;.png</code>, with one file for every frame in the split.</p>
    </div>
    <div class="feature-grid">
      <div class="card feature"><div class="feature-accent"></div><h3>Segmentation</h3><p><code>eval seg-2d</code> and <code>eval seg-3d</code> report class IoU and mean IoU for images and point clouds.</p></div>
      <div class="card feature"><div class="feature-accent"></div><h3>Depth</h3><p><code>eval depth</code> scores 16-bit millimeter depth maps from stereo or RGB-D methods.</p></div>
      <div class="card feature"><div class="feature-accent"></div><h3>Odometry</h3><p><code>eval odom</code> compares a trajectory in TUM format with the released poses.</p></div>
    </div>
    <div class="card citation-card code-block">
<pre>DATA=~/rellis3d_dataset
rellis3d-devkit eval seg-2d --pred-dir ./preds_2d --gt-dir $DATA/Rellis-3D \
    --split-manifest $DATA/test.lst -o seg2d_report.json
rellis3d-devkit eval validate seg2d_report.json</pre>
    </div>
    <p class="table-note"><code>eval validate</code> accepts only reports made with an official split list. To score a subset without one, add <code>--partial</code> to the evaluation command.</p>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Export and view</p><h2>Use the data in other tools.</h2></div>
      <p>Trajectory export needs the scan poses and their times, which come with <code>lidar-seg</code>, <code>vel-seg</code> and <code>odometry</code>.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Command</th><th>Result</th></tr></thead>
        <tbody>
          <tr><td>export tum-traj 00000 -o 00000_gt.txt</td><td>Timestamped trajectory in TUM format</td></tr>
          <tr><td>export kitti 00000 -o ./kitti_00000 --images --depth</td><td>KITTI folder layout with the calibration of the depth maps</td></tr>
          <tr><td>export rgbd-ply 00000 364 --color semantic -o frame364_sem.ply</td><td>Dense point cloud colored by class</td></tr>
          <tr><td>export mcap 00000 -o 00000.mcap</td><td>Transforms, poses and frame index for Foxglove (<code>mcap</code> extra)</td></tr>
          <tr><td>viz 00000 --stride 2 --max-frames 100</td><td>Interactive 3D view in Rerun (<code>viz</code> extra)</td></tr>
          <tr><td>audit --root ~/rellis3d_dataset</td><td>A check of your local copy for missing or invalid files</td></tr>
        </tbody>
      </table>
    </div>
    <p class="table-note">Put <code>rellis3d-devkit</code> before each command.</p>
  </div>
</section>

<section class="section">
  <div class="wrap split split--code">
    <div>
      <p class="eyebrow">Optional parts</p>
      <h2>Extras and coding agents.</h2>
      <p class="lead">Install only the extras you use: <code>bag</code> for ROS 1 bags, <code>torch</code>, <code>viz</code>, <code>mcap</code>, <code>mcp</code>, or <code>all</code>.</p>
      <p>The devkit also includes skills for coding agents such as Claude Code and Codex, and an MCP server that lets an agent look up calibration, inspect a local copy and run the evaluators.</p>
    </div>
    <div class="card citation-card">
<pre># Install with an extra
pip install "rellis3d-devkit[viz] @ git+https://github.com/{{ site.devkit.repository }}.git"

# Add the skills to a coding agent
rellis3d-devkit agent install-skills --target claude
rellis3d-devkit agent install-skills --target codex

# Print the MCP server configuration (mcp extra)
rellis3d-devkit agent mcp-config</pre>
    </div>
  </div>
</section>
