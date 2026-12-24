# RELLIS-3D dataset website

Jekyll source for https://unmannedlab.org/RELLIS-3D/. It lives on the `pages` branch, which shares no history with `main`.

## Local preview

```bash
bundle config set --local path vendor/bundle
bundle install
bundle exec jekyll serve --no-watch
```

Then open http://127.0.0.1:4000/RELLIS-3D/.

## Data files

`_data/` holds download links and sizes, sequences, classes and calibration values taken from the
[rellis3d-devkit](https://github.com/unmannedlab/rellis3d-devkit) registry. Update them when the registry changes.
Route lengths and maps come from the released `poses.txt` files.
