# Assessing Generalization & Catastrophic Forgetting in Multi-domain Continual Learning

The project page for the 2026 undergraduate honors thesis by Alan Zheng, Faisal Qureshi and Kourosh Davoudi
(Ontario Tech University, VCLab).

It is a static site with no build step:

- `index.html`: the page (abstract, key findings, methods, interactive result tables, citation)
- `assets/2026_alan_undergraduate_honors_thesis.pdf`: the report, which is downloadable and viewable on the page
- `assets/js/viewer.js`: the in-page PDF viewer. It uses PDF.js from a CDN and falls back to the browser's native viewer.
- `assets/js/results.js`: the result tables, transcribed from the thesis
- `assets/js/tsne.js`: the interactive 2D/3D t-SNE transition viewer. 3D loads three.js from a CDN only when selected, and `?view=3d` opens the page in 3D.
- `assets/data/tsne/`: packed t-SNE data, generated from the thesis plot CSVs by:

  ```sh
  python tools/build_tsne_data.py <path-to>/mtil/plots
  ```

## Preview locally

The PDF viewer must be served over HTTP. Opening the file directly falls back to the native viewer.

```sh
python -m http.server 8000
# open http://localhost:8000
```

## Deploy to GitHub Pages

1. Push this folder to a GitHub repository.
2. Go to **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, then pick `main` and `/ (root)`.
3. The site is published at `https://<user>.github.io/<repo>/`.

To update the report, replace `assets/2026_alan_undergraduate_honors_thesis.pdf` and keep the same filename.
