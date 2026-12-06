# experiments

A bench of small web app experiments. Plain HTML/CSS/JS, no build step,
served by GitHub Pages from the repo root.

## Run locally

```sh
python3 -m http.server 8000
```

## Add an experiment

1. Create `experiments/<slug>/index.html` (self-contained).
2. Add a `{ slug, title, icon, description, added }` entry to the top of
   `experiments.json`.

## Experiments

- **Unreflect** — separates a window photo into scene and reflection (DSRNet via ONNX Runtime Web).
- **Pulsify** — reads your pulse from the webcam (remote photoplethysmography).
