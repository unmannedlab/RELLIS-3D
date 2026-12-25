---
layout: default
title: Platform
permalink: /platform/
description: The RELLIS-3D recording vehicle, sensors and calibration.
---

<section class="page-hero">
  <div class="wrap page-hero__grid">
    <div>
      <p class="eyebrow">Recording platform</p>
      <h1>A Warthog carrying two LiDARs and three cameras.</h1>
      <p>The sequences were recorded with a Clearpath Warthog on 13 and 15 February 2020. The full ROS bags contain data from every sensor.</p>
      <a class="button" href="https://clearpathrobotics.com/warthog-unmanned-ground-vehicle-robot/">View the Warthog platform</a>
    </div>
    <figure class="image-frame">
      <img src="{{ '/images/platform_ros.png' | relative_url }}" alt="Warthog model with its sensor frames in RViz">
      <figcaption class="caption">The vehicle and its sensor frames in RViz.</figcaption>
    </figure>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head"><div><p class="eyebrow">Sensors</p><h2>What is on the vehicle.</h2></div></div>
    <div class="sensor-grid">
      <div class="card sensor-card"><h3>64-channel LiDAR</h3><p><a href="https://ouster.com/products/os1-lidar-sensor">Ouster OS1</a>. The point clouds with manual labels come from this sensor.</p></div>
      <div class="card sensor-card"><h3>32-channel LiDAR</h3><p>Velodyne Ultra Puck (VLP-32C). Its labels are transferred from the Ouster scans.</p></div>
      <div class="card sensor-card"><h3>Color camera</h3><p><a href="https://www.baslerweb.com/en/products/cameras/area-scan-cameras/ace/aca1920-50gc/">Basler acA1920-50gc</a> with a 16 mm Edmund Optics lens, recording at 1920×1200.</p></div>
      <div class="card sensor-card"><h3>Stereo camera</h3><p><a href="https://nerian.com/products/karmin2-3d-stereo-camera/">Nerian Karmin2</a> with SceneScan. Rectified pairs are released at 800×592.</p></div>
      <div class="card sensor-card"><h3>GNSS/INS</h3><p><a href="https://www.vectornav.com/products/vn-300">VectorNav VN-300</a>, a dual-antenna inertial navigation system.</p></div>
      <div class="card sensor-card"><h3>Vehicle odometry</h3><p>Wheel odometry, the Warthog's own IMU and filtered odometry are included in the full ROS bags.</p></div>
    </div>
    <figure class="image-frame layout-figure">
      <img src="{{ '/images/sensor_setup.png' | relative_url }}" alt="Front, side and top drawings of the sensor layout with spacing dimensions">
      <figcaption class="caption">Sensor layout from the paper. For computation, use the calibration below.</figcaption>
    </figure>
  </div>
</section>

<section class="section section--paper" id="calibration">
  <div class="wrap">
    <div class="section-head">
      <div>
        <p class="eyebrow">Calibration, 24 December 2026</p>
        <h2>Sensor poses in the Ouster frame.</h2>
      </div>
      <p>These values were estimated from the five driving sequences and replace earlier calibrations. The cameras were measured again in release <code>2026-12-24c</code>. Each row is the pose of a sensor in <code>os1_lidar</code>, so it maps points from that sensor into the Ouster frame.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Frame</th><th>Sensor</th><th>Translation x, y, z (m)</th><th>Rotation roll, pitch, yaw (deg)</th></tr></thead>
        <tbody>
          {% for row in site.data.calibration %}
          <tr><td>{{ row.frame }}</td><td>{{ row.label }}</td><td><code>{{ row.xyz }}</code></td><td><code>{{ row.rpy }}</code></td></tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    <p class="table-note">The table is rounded. The rotation of the color camera is given for each sequence and differs by up to 0.14° between them; the row shows the mean. Load the full matrices, intrinsics, IMU transforms and clock offsets from the bundle, or with <code>Calibration.for_sequence("00000")</code> in the <a href="{{ '/devkit/' | relative_url }}">devkit</a>. LiDAR points land within 0.2 px of hand-labeled object outlines in the color image on average, against 3.2 px with the release before. The current depth maps were made with this calibration.</p>
    <div class="button-row">
      <a class="button" href="{{ site.data.packages.calib_bundle.url }}">Download calibration bundle</a>
      <a class="button button--quiet" href="{{ site.data.packages.release_notes.url }}">Release notes</a>
      <a class="button button--quiet" href="https://github.com/unmannedlab/RELLIS-3D/tree/main/calibration">Calibration tools</a>
    </div>
  </div>
</section>

<section class="section" id="poses">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Scan poses, 24 December 2026</p><h2>A pose and a time for every Ouster scan.</h2></div>
      <p>The poses were re-estimated from the driving data with LiDAR-inertial odometry, scan matching between passes of the same place, and the measured direction of gravity. They replace the poses of June 2021 row for row.</p>
    </div>
    <div class="feature-grid">
      <div class="card feature"><div class="feature-accent"></div><h3>Places seen twice</h3><p>Where a drive passes the same place again, the scans now agree within 3 cm in the median, and within 4.5 cm where every match nearby was left out of the solve. With the 2021 poses they were 14–20 cm apart.</p></div>
      <div class="card feature"><div class="feature-accent"></div><h3>Height</h3><p>Every pose is tied to gravity. Along a drive, map height now follows the height that gravity gives to within 0.05–0.15 m. With the 2021 poses it bent away by 0.4–1.1 m.</p></div>
      <div class="card feature"><div class="feature-accent"></div><h3>Times and image poses</h3><p><code>times.txt</code> gives the time of each pose, <code>poses_mid.txt</code> the pose at mid-sweep, and <code>poses_image.txt</code> the Ouster pose at the moment of each color image.</p></div>
    </div>
    <p class="table-note">There is no independent height reference: the slope of a drive is good to about 0.05–0.1°, which is 9–17 cm over 100 m. Sequence 00000 passes no place twice, so its drift cannot be checked. The release notes list the other limits.</p>
    <div class="button-row">
      <a class="button" href="{{ site.data.packages.lidar_poses.url }}">Download scan poses</a>
      <a class="button button--quiet" href="{{ site.data.packages.release_notes.url }}">Release notes</a>
    </div>
  </div>
</section>
