---
layout: default
title: Annotation
permalink: /annotation/
description: RELLIS-3D semantic classes, label format, class statistics and official splits.
---

<section class="page-hero">
  <div class="wrap page-hero__grid">
    <div>
      <p class="eyebrow">Semantic annotation</p>
      <h1>Twenty classes shared by images and point clouds.</h1>
      <p>The ontology builds on RUGD and adds classes for mud, man-made barriers and rubble. Puddles and deep water are separate classes because they pose different risks to a vehicle.</p>
      <div class="button-row">
        <a class="button" href="{{ site.data.packages.ontology.url }}">Download ontology</a>
        <a class="button button--quiet" href="{{ '/download/' | relative_url }}">Download labels</a>
      </div>
    </div>
    <figure class="image-frame">
      <img src="{{ '/images/data_example.jpg' | relative_url }}" alt="Example images and LiDAR scans with their semantic labels">
      <figcaption class="caption">Images and LiDAR scans with their labels.</figcaption>
    </figure>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Classes</p><h2>Label IDs and colors.</h2></div>
      <p>Files store the sparse ID in parentheses, from 0 to 34. For training, the devkit maps these to 0–19 in the order shown and back again.</p>
    </div>
    <ul class="class-grid" aria-label="Semantic classes">
      {% for c in site.data.classes %}<li style="border-left-color: {{ c.color }};">{{ c.name }} ({{ c.raw_id }})</li>
      {% endfor %}
    </ul>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head"><div><p class="eyebrow">Examples</p><h2>Labels over camera frames.</h2></div></div>
    <div class="media-pair">
      <figure class="image-frame"><img src="{{ '/images/samples/rubble_rgb.jpg' | relative_url }}" loading="lazy" alt="Rubble pile beside a grass field"><figcaption class="caption">Sequence 00003, frame 750.</figcaption></figure>
      <figure class="image-frame"><img src="{{ '/images/samples/rubble_label.jpg' | relative_url }}" loading="lazy" alt="Labels for the rubble pile, grass, bushes and trees"><figcaption class="caption">Rubble, grass, bush, tree, mud and sky.</figcaption></figure>
      <figure class="image-frame"><img src="{{ '/images/samples/puddle_rgb.jpg' | relative_url }}" loading="lazy" alt="Puddles across a muddy trail"><figcaption class="caption">Sequence 00004, frame 1348.</figcaption></figure>
      <figure class="image-frame"><img src="{{ '/images/samples/puddle_label.jpg' | relative_url }}" loading="lazy" alt="Labels separating the puddles from the mud and grass"><figcaption class="caption">Puddles are labeled separately from the mud around them.</figcaption></figure>
    </div>
  </div>
</section>

<section class="section" id="splits">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Official splits</p><h2>Frames per split.</h2></div>
      <p>Use these lists to compare with published results. The image lists cover 5,957 of the 6,234 annotated images; 277 belong to no split.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Data</th><th>Train</th><th>Validation</th><th>Test</th><th>Total</th><th>File</th></tr></thead>
        <tbody>
          <tr><td>Images</td><td>3,302</td><td>983</td><td>1,672</td><td>5,957</td><td><a href="{{ site.data.packages.image_split.url }}">Image split lists</a></td></tr>
          <tr><td>LiDAR scans</td><td>7,800</td><td>2,413</td><td>3,343</td><td>13,556</td><td><a href="{{ site.data.packages.lidar_split.url }}">LiDAR split lists</a></td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section class="section section--paper">
  <div class="wrap">
    <div class="section-head">
      <div><p class="eyebrow">Class balance</p><h2>A few classes cover most of the scene.</h2></div>
      <p>Expect strong imbalance when training. Several classes appear in only a small share of pixels and points.</p>
    </div>
    <div class="media-pair">
      <figure class="image-frame"><img src="{{ '/images/img_dist.png' | relative_url }}" loading="lazy" alt="Bar chart of image pixels per class"><figcaption class="caption">Image labels.</figcaption></figure>
      <figure class="image-frame"><img src="{{ '/images/pt_dist.png' | relative_url }}" loading="lazy" alt="Bar chart of LiDAR points per class"><figcaption class="caption">LiDAR labels.</figcaption></figure>
    </div>
  </div>
</section>
