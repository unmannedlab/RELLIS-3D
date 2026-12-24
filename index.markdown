---
layout: default
title: Home
permalink: /
---

<section class="hero">
  <div class="hero__background" aria-hidden="true">
    <img src="{{ '/images/hero.jpg' | relative_url }}" alt="">
  </div>
  <div class="hero__shade" aria-hidden="true"></div>
  <div class="wrap hero__inner">
    <p class="eyebrow">Off-road multimodal dataset</p>
    <h1>RELLIS-3D</h1>
    <p class="hero__lead">Annotated LiDAR scans, camera images and dense metric depth, recorded by a ground robot driving off-road trails at Texas A&amp;M University's RELLIS campus.</p>
    <div class="hero__actions">
      <a class="button button--light" href="{{ '/download/' | relative_url }}">Download the data</a>
      <a class="button button--ghost" href="{{ '/devkit/' | relative_url }}">Use the devkit</a>
      <a class="button button--ghost" href="https://arxiv.org/abs/2011.12954">Read the paper</a>
    </div>
    <div class="hero__stats" aria-label="Dataset highlights">
      <div class="stat"><strong>13,556</strong><span>annotated LiDAR scans</span></div>
      <div class="stat"><strong>6,234</strong><span>annotated images with aligned depth</span></div>
      <div class="stat"><strong>20</strong><span>semantic classes, including void</span></div>
      <div class="stat"><strong>5</strong><span>recorded sequences</span></div>
    </div>
  </div>
</section>

<section class="partner-band">
  <div class="wrap partner-grid">
    <p>Developed by Texas A&amp;M University and DEVCOM Army Research Laboratory</p>
    <div class="partner-logos">
      <a href="https://www.tamu.edu/"><img src="{{ '/images/tamu_logo.png' | relative_url }}" alt="Texas A&amp;M University"></a>
      <a href="https://www.arl.army.mil/"><img src="{{ '/images/arl_logo.png' | relative_url }}" alt="DEVCOM Army Research Laboratory"></a>
    </div>
  </div>
</section>

<section class="section">
  <div class="wrap split">
    <div>
      <p class="eyebrow">Labels</p>
      <h2>Separate labels for each kind of terrain.</h2>
      <p class="lead">Grass, mud, puddles, bushes and rubble are separate classes, so a model can learn where a robot can drive. Drag the slider to compare a camera frame with its labels.</p>
      <p>The class list builds on the <a href="http://rugd.vision/">RUGD</a> ontology and adds mud, barriers and rubble. The same classes are used for images and point clouds.</p>
      <div class="button-row"><a class="button button--quiet" href="{{ '/annotation/' | relative_url }}">See all classes and splits</a></div>
    </div>
    <figure class="mini-compare" data-compare>
      <div class="mini-compare__images">
        <img src="{{ '/images/samples/barriers_rgb.jpg' | relative_url }}" width="960" height="600" alt="Camera frame of a muddy grass trail between orange and white barriers">
        <img src="{{ '/images/samples/barriers_label.jpg' | relative_url }}" width="960" height="600" alt="The same frame with semantic labels overlaid in color">
      </div>
      <input class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Reveal the semantic labels">
      <figcaption class="caption">Sequence 00001, frame 1740. Labels on the left, camera image on the right.</figcaption>
    </figure>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head">
      <div>
        <p class="eyebrow">New in December 2026</p>
        <h2>Dense depth for every annotated image.</h2>
      </div>
      <p>Each of the 6,234 annotated frames now has a metric depth map, together with rectified stereo pairs. The sensor calibration and the pose of every LiDAR scan were re-estimated from the driving data.</p>
    </div>
    <figure class="image-frame">
      <img src="{{ '/images/stereo_depth_overview.jpg' | relative_url }}" loading="lazy" alt="Stereo image, stereo depth, LiDAR-fused depth, color image and aligned color depth for one frame of each sequence">
      <figcaption class="caption">One frame per sequence. Left to right: rectified stereo image, stereo-only depth, depth fused with LiDAR, color image, and depth aligned to the color image.</figcaption>
    </figure>
    <div class="button-row section-actions"><a class="button" href="{{ '/download/' | relative_url }}#depth">Get the depth data</a><a class="button button--quiet" href="{{ '/platform/' | relative_url }}#calibration">See the calibration</a><a class="button button--quiet" href="{{ '/platform/' | relative_url }}#poses">See the scan poses</a></div>
  </div>
</section>

<section class="section" id="devkit">
  <div class="wrap split split--code">
    <div>
      <p class="eyebrow">Devkit</p>
      <h2>Load, evaluate and export with one Python package.</h2>
      <p class="lead"><a href="https://github.com/{{ site.devkit.repository }}">rellis3d-devkit</a> downloads the packages you pick, reads synchronized frames with their calibration, and scores predictions on the official splits.</p>
      <div class="button-row"><a class="button" href="{{ '/devkit/' | relative_url }}">Get started</a><a class="button button--quiet" href="https://github.com/{{ site.devkit.repository }}">View on GitHub</a></div>
    </div>
    <div class="card citation-card">
<pre>pip install git+https://github.com/{{ site.devkit.repository }}.git

rellis3d-devkit info
rellis3d-devkit download --task example \
    --out ~/rellis3d_dataset</pre>
    </div>
  </div>
</section>

<section class="section section--paper" id="benchmarks">
  <div class="wrap">
    <div class="section-head">
      <div>
        <p class="eyebrow">Published baselines</p>
        <h2>Mud and water are still hard to segment.</h2>
      </div>
      <p>IoU (%) on the test split for a selection of classes. The <a href="https://github.com/unmannedlab/RELLIS-3D#benchmarks">dataset repository</a> has the full tables.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model</th><th>Input</th><th>Grass</th><th>Tree</th><th>Bush</th><th>Mud</th><th>Person</th><th>Puddle</th><th>Rubble</th><th>Barrier</th><th>Water</th></tr></thead>
        <tbody>
          <tr><td>HRNet+OCR</td><td>Image</td><td>90.20</td><td>80.53</td><td>76.76</td><td>43.29</td><td>89.48</td><td>73.94</td><td>62.03</td><td>54.86</td><td>0.72</td></tr>
          <tr><td>GSCNN</td><td>Image</td><td>84.95</td><td>78.52</td><td>70.33</td><td>45.52</td><td>90.31</td><td>71.49</td><td>66.03</td><td>55.12</td><td>0.94</td></tr>
          <tr><td>SalsaNext</td><td>LiDAR</td><td>64.74</td><td>79.04</td><td>72.90</td><td>9.58</td><td>83.17</td><td>23.20</td><td>5.01</td><td>75.89</td><td>0.00</td></tr>
          <tr><td>KPConv</td><td>LiDAR</td><td>56.41</td><td>49.25</td><td>58.45</td><td>0.00</td><td>81.20</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head">
      <div>
        <p class="eyebrow">Citation</p>
        <h2>Cite the dataset.</h2>
      </div>
      <p>Please cite the ICRA 2021 paper if RELLIS-3D supports your research.</p>
    </div>
    <div class="card citation-card">
<pre>@inproceedings{jiang2021rellis3d,
  title={RELLIS-3D Dataset: Data, Benchmarks and Analysis},
  author={Jiang, Peng and Osteen, Philip and Wigness, Maggie and Saripalli, Srikanth},
  booktitle={2021 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={1110--1116},
  year={2021},
  doi={10.1109/ICRA48506.2021.9561251}
}</pre>
    </div>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head"><div><p class="eyebrow">Collaborators</p><h2>Research contributors.</h2></div></div>
    <div class="collab-list">
      <div class="card collab"><h3><a href="https://www.tamu.edu/">Texas A&amp;M University</a></h3><p>Peng Jiang, Srikanth Saripalli</p></div>
      <div class="card collab"><h3><a href="https://www.arl.army.mil/">DEVCOM Army Research Laboratory</a></h3><p>Philip Osteen, Maggie Wigness</p></div>
    </div>
    <p class="license-note">The dataset is copyrighted by the authors and published under the <a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License</a>. The devkit code is released under the Apache License 2.0.</p>
  </div>
</section>

<script>
  document.querySelectorAll('[data-compare]').forEach(function (figure) {
    var images = figure.querySelector('.mini-compare__images');
    var slider = figure.querySelector('input');
    var update = function () { images.style.setProperty('--divider', slider.value + '%'); };
    slider.addEventListener('input', update);
    update();
  });
</script>
