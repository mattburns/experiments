# Rebuilding `dsrnet_s.onnx`

The model in the parent folder is the small variant of
[DSRNet](https://github.com/mingcv/DSRNet) (Hu & Guo, "Single Image Reflection
Separation via Component Synergy", ICCV 2023), licensed Apache-2.0 (see
`LICENSE-DSRNet`). It is bundled with the VGG19 feature layers it needs, taken
from torchvision's ImageNet weights.

Changes from upstream: the layers are re-declared in `dsr.py` with the same
parameter names, the custom autograd LayerNorm is written as plain ops, channel
splits use fixed sizes, and the weights are stored as float16 (cast back to
float32 when the model loads, so it computes in float32).

```sh
git clone --depth 1 https://github.com/mingcv/DSRNet
python3 -m venv venv
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install onnx
venv/bin/python export.py . DSRNet/weights/dsrnet_s_epoch14.pt s ../dsrnet_s.onnx
rm ../dsrnet_s.onnx.fp32.onnx
```

Input `image`: RGB, 0–1, NCHW, height and width multiples of 32.
Outputs `scene` and `reflection`: same shape, clamped to 0–1.

If the file size changes, update `MODEL_BYTES` in `../worker.js`.

`dsr.py` also declares the full-size DSRNet (`variant='l'` / `'l_nature'`,
weights linked from the upstream README). It removes more but is about 270 MB
at float16, over GitHub's 100 MB file limit, so it isn't used here.
