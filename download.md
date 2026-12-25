---
layout: default
title: Download
permalink: /download/
description: Download RELLIS-3D images, LiDAR scans, labels, depth, calibration and ROS bags.
---
{% assign p = site.data.packages %}

<section class="page-hero">
  <div class="wrap page-hero__grid page-hero__grid--code">
    <div>
      <p class="eyebrow">Dataset access</p>
      <h1>Take only the parts you need.</h1>
      <p>Every file is on Hugging Face and can be downloaded on its own. If you are new to the dataset, start with the two small example packages.</p>
      <div class="button-row">
        <a class="button" href="{{ p.image_examples.url }}">Image examples ({{ p.image_examples.size }})</a>
        <a class="button" href="{{ p.lidar_example.url }}">LiDAR examples ({{ p.lidar_example.size }})</a>
      </div>
    </div>
    <div class="card citation-card">
<pre># Download by task with the devkit
rellis3d-devkit download --task rgb-seg \
    --out ~/rellis3d_dataset

# Or copy the whole bucket
hf buckets sync hf://buckets/maskjp/RELLIS3D \
    ./rellis3d</pre>
    </div>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Packages</p><h2>Images, point clouds and labels.</h2></div>
      <p>Archives unpack into a shared <code>Rellis-3D/</code> folder with one directory per sequence. You can also <a href="https://huggingface.co/buckets/maskjp/RELLIS3D">browse the bucket</a>.</p>
    </div>
    <div class="table-wrap">
      <table class="download-table">
        <thead><tr><th>Package</th><th>Contents</th><th>Size</th><th>Link</th></tr></thead>
        <tbody>
          <tr><td>Color images</td><td>13,556 Basler images at 1920×1200, JPEG</td><td>{{ p.images_full.size }}</td><td><a href="{{ p.images_full.url }}">Download</a></td></tr>
          <tr><td>Image labels, IDs</td><td>6,234 label masks for training and evaluation, PNG</td><td>{{ p.image_labels_id.size }}</td><td><a href="{{ p.image_labels_id.url }}">Download</a></td></tr>
          <tr><td>Image labels, color</td><td>The same masks in display colors</td><td>{{ p.image_labels_color.size }}</td><td><a href="{{ p.image_labels_color.url }}">Download</a></td></tr>
          <tr><td>Image splits</td><td>Train, validation and test lists</td><td>{{ p.image_split.size }}</td><td><a href="{{ p.image_split.url }}">Download</a></td></tr>
          <tr><td>Ouster scans</td><td>13,556 point clouds in SemanticKITTI format</td><td>{{ p.os1_bin.size }}</td><td><a href="{{ p.os1_bin.url }}">Download</a></td></tr>
          <tr><td>Ouster labels</td><td>Point labels in SemanticKITTI format, corrected June 2021</td><td>{{ p.os1_labels.size }}</td><td><a href="{{ p.os1_labels.url }}">Download</a></td></tr>
          <tr><td>Ouster color PLY</td><td>Labeled clouds with color. Open with CloudCompare or Open3D</td><td>{{ p.os1_color_ply.size }}</td><td><a href="{{ p.os1_color_ply.url }}">Download</a></td></tr>
          <tr><td>Velodyne scans</td><td>VLP-32C point clouds in SemanticKITTI format</td><td>{{ p.vel_bin.size }}</td><td><a href="{{ p.vel_bin.url }}">Download</a></td></tr>
          <tr><td>Velodyne labels</td><td>Point labels transferred from Ouster</td><td>{{ p.vel_labels.size }}</td><td><a href="{{ p.vel_labels.url }}">Download</a></td></tr>
          <tr><td>Scan poses</td><td>A pose and a time for every Ouster scan, re-estimated December 2026. The <a href="{{ p.lidar_poses_20210614.url }}">June 2021 poses</a> remain available</td><td>{{ p.lidar_poses.size }}</td><td><a href="{{ p.lidar_poses.url }}">Download</a></td></tr>
          <tr><td>LiDAR splits</td><td>Train, validation and test lists</td><td>{{ p.lidar_split.size }}</td><td><a href="{{ p.lidar_split.url }}">Download</a></td></tr>
          <tr><td>Calibration</td><td>All sensors, release <code>2026-12-24c</code>, which the current depth maps were made with. <a href="{{ p.calib_bundle_20261224b.url }}">Release 2026-12-24b</a> and the <a href="{{ p.calib_bundle_20261222.url }}">22 December 2026 calibration</a> remain available. Older versions are in the <a href="https://huggingface.co/buckets/maskjp/RELLIS3D/tree/calibration/archive">archive</a></td><td>{{ p.calib_bundle.size }}</td><td><a href="{{ p.calib_bundle.url }}">Download</a></td></tr>
          <tr><td>Ontology</td><td>Class IDs, names and colors</td><td>{{ p.ontology.size }}</td><td><a href="{{ p.ontology.url }}">Download</a></td></tr>
        </tbody>
      </table>
    </div>
    <p class="table-note">In mainland China, the dataset is also on <a href="https://pan.baidu.com/s/1akqSm7mpIMyUJhn_qwg3-w?pwd=4gk3">Baidu Pan</a> (code <code>4gk3</code>).</p>
  </div>
</section>

<section class="section section--paper" id="depth">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Added December 2026</p><h2>Depth and stereo.</h2></div>
      <p>Depth maps are 16-bit PNGs in millimeters, where 0 means no measurement. There is one for each of the 6,234 annotated images.</p>
    </div>
    <div class="table-wrap">
      <table class="download-table">
        <thead><tr><th>Package</th><th>Use it for</th><th>Resolution</th><th>Median difference to Ouster, 1.5–40 m, by sequence</th><th>Size</th><th>Link</th></tr></thead>
        <tbody>
          <tr><td>Color-aligned depth</td><td>RGB-D work with the color images and their labels</td><td>1920×1200</td><td>7.1–14.2 cm</td><td>{{ p.depth_basler_rgbd.size }}</td><td><a href="{{ p.depth_basler_rgbd.url }}">Download</a></td></tr>
          <tr><td>LiDAR-fused depth</td><td>The most accurate depth in the stereo view</td><td>800×592</td><td>5.8–14.6 cm</td><td>{{ p.depth_fused_os1_stereo.size }}</td><td><a href="{{ p.depth_fused_os1_stereo.url }}">Download</a></td></tr>
          <tr><td>Stereo-only depth</td><td>Comparisons with LiDAR, since no LiDAR is used per frame</td><td>800×592</td><td>9.9–23.8 cm</td><td>{{ p.depth_stereo_pure.size }}</td><td><a href="{{ p.depth_stereo_pure.url }}">Download</a></td></tr>
          <tr><td>Stereo pairs</td><td>Running your own stereo method</td><td>800×592</td><td>Not applicable</td><td>{{ p.nerian_rectified_stereo.size }}</td><td><a href="{{ p.nerian_rectified_stereo.url }}">Download</a></td></tr>
        </tbody>
      </table>
    </div>
    <p class="table-note">These are the maps of depth release <code>2026-12-24c</code>, rendered with the current calibration; the <a href="{{ p.depth_release_notes.url }}">release notes</a> describe them and their limits. The first two products use Ouster points as input, so their difference to the same LiDAR is not an independent accuracy test. Content farther than about 45 m is rendered too near. The stereo pairs are unchanged.</p>
    <p class="table-note">The maps of 22 December 2026 remain available: <a href="{{ p.depth_basler_rgbd_20261222.url }}">color-aligned</a>, <a href="{{ p.depth_fused_os1_stereo_20261222.url }}">LiDAR-fused</a>, <a href="{{ p.depth_stereo_pure_20261222.url }}">stereo-only</a>, with their <a href="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/depth/REPORT.md">verification report</a>. They pair with the calibration of that date. Turn a depth map into points with the calibration it was rendered with: <code>seq.released_depth_calib</code> in the devkit reads it from the unpacked depth archives.</p>
  </div>
</section>

<section class="section" id="bags">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">ROS bags</p><h2>Raw recordings by sequence.</h2></div>
      <p>Synced bags hold matched Ouster scans and color images. Full bags add every other topic and the transforms. Each map shows the route from the LiDAR poses.</p>
    </div>
    <div class="trajectory-grid">
      {% for s in site.data.sequences %}
      <article class="card trajectory-card">
        <div class="trajectory-card__map"><img src="{{ '/images/trajectories/' | append: s.name | append: '.svg' | relative_url }}" alt="Route map for sequence {{ s.name }}" loading="lazy"></div>
        <div class="trajectory-card__body">
          <h3>Sequence {{ s.name }}</h3>
          <p class="trajectory-date">Recorded {{ s.date | date: "%-d %B %Y" }}</p>
          <dl class="trajectory-meta">
            <div><dt>Scans</dt><dd>{{ s.scans }}</dd></div>
            <div><dt>Labeled images</dt><dd>{{ s.annotated }}</dd></div>
            <div><dt>Route</dt><dd>{{ s.length_m }} m</dd></div>
          </dl>
          <div class="button-row">
            <a class="button" href="{{ s.synced_url }}">Synced ({{ s.synced_gb }} GB)</a>
            <a class="button button--quiet" href="{{ s.merged_url }}">Full ({{ s.merged_gb }} GB)</a>
            <a href="{{ s.raw_url }}">Original split files</a>
          </div>
        </div>
      </article>
      {% endfor %}
      <article class="card trajectory-example">
        <h3>60-second examples</h3>
        <p>Check your tools on a short clip before downloading a full sequence.</p>
        <ul>
          <li><a href="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_synced.bag.zip">Synced example</a> (2 GB)</li>
          <li><a href="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_merged.bag.zip">Full example</a> (4.2 GB)</li>
          <li><a href="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/bags/examples/example_raw.bag.zip">Original split example</a> (4.3 GB)</li>
        </ul>
      </article>
    </div>
    <p class="table-note">On the maps, the white marker is the start, the orange marker is the end, and each map has its own scale.</p>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">ROS topics</p><h2>Main topics in the full bags.</h2></div>
      <p>The <a href="https://github.com/unmannedlab/RELLIS-3D#ros-bag-raw-data">dataset repository</a> lists every topic.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Topic</th><th>Message type</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td>/os1_cloud_node/points</td><td>sensor_msgs/PointCloud2</td><td>Ouster point cloud (also in synced bags)</td></tr>
          <tr><td>/pylon_camera_node/image_raw</td><td>sensor_msgs/Image</td><td>Basler color image (also in synced bags)</td></tr>
          <tr><td>/pylon_camera_node/camera_info</td><td>sensor_msgs/CameraInfo</td><td>Basler camera parameters (also in synced bags)</td></tr>
          <tr><td>/velodyne_points</td><td>sensor_msgs/PointCloud2</td><td>Velodyne point cloud</td></tr>
          <tr><td>/nerian/left/image_raw</td><td>sensor_msgs/Image</td><td>Left stereo image</td></tr>
          <tr><td>/nerian/right/image_raw</td><td>sensor_msgs/Image</td><td>Right stereo image</td></tr>
          <tr><td>/vectornav/IMU</td><td>sensor_msgs/Imu</td><td>VN-300 inertial data</td></tr>
          <tr><td>/vectornav/GPS</td><td>sensor_msgs/NavSatFix</td><td>VN-300 position</td></tr>
          <tr><td>/os1_cloud_node/imu</td><td>sensor_msgs/Imu</td><td>Ouster inertial data</td></tr>
          <tr><td>/imu/data</td><td>sensor_msgs/Imu</td><td>Filtered Warthog inertial data</td></tr>
          <tr><td>/odometry/filtered</td><td>nav_msgs/Odometry</td><td>Fused wheel and inertial odometry</td></tr>
          <tr><td>/tf, /tf_static</td><td>tf2_msgs/TFMessage</td><td>Transforms as recorded. Use the current calibration for new work</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>
