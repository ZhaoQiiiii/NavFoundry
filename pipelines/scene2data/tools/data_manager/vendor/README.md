# Vendored browser 3DGS renderer

`gaussian-splats-3d.bundle.min.js` exposes `window.GaussianSplats3D` and `window.THREE` for the
Scene2Data review page. It is bundled offline from:

- `@mkkellogg/gaussian-splats-3d` `0.4.7` (MIT)
- `three` `0.160.1` (MIT)

with `esbuild@0.25.10` (`--bundle --format=iife --minify --target=es2020`). External URL literals
are slash-escaped so generated review pages remain fully offline and contain no literal `http(s)://`.

The review page uses the full Gaussian Splatting path (`sphericalHarmonicsDegree: 3`, scale/rotation/opacity/covariance splats, CPU/WASM depth sorting) with `sharedMemoryForWorkers: false` so no cross-origin isolation headers are required.

License texts are in `LICENSE.gaussian-splats-3d.txt` and `LICENSE.three.txt`.
