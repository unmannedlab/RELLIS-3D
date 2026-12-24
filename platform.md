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
        <p class="eyebrow">Calibration, 22 December 2026</p>
        <h2>Sensor poses in the Ouster frame.</h2>
      </div>
      <p>These values replace the original calibration. Each row is the pose of a sensor in <code>os1_lidar</code>, so it maps points from that sensor into the Ouster frame.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Frame</th><th>Sensor</th><th>Translation x, y, z (m)</th><th>Rotation roll, pitch, yaw (deg)</th></tr></thead>
        <tbody>
          {% for row in site.data.calibration %}
          <tr><td>{{ row.frame }}</td><td>{{ row.label }}</td><td><code>{{ row.xyz }}</code></td><td><code>{{ row.rpy }}</code>{% if row.rpy_feb15 %} on 13 February<br><code>{{ row.rpy_feb15 }}</code> on 15 February{% endif %}</td></tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    <p class="table-note">The table is rounded. Load the full matrices, intrinsics and IMU transforms from the bundle, or with <code>Calibration.for_sequence("00000")</code> in the <a href="{{ '/devkit/' | relative_url }}">devkit</a>, which picks the right values for each recording day.</p>
    <div class="button-row">
      <a class="button" href="{{ site.data.packages.calib_bundle.url }}">Download calibration bundle</a>
      <a class="button button--quiet" href="https://github.com/unmannedlab/RELLIS-3D/tree/main/calibration">Calibration tools</a>
    </div>
  </div>
</section>
