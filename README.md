# AI model files

Downloaded by `python src/cutout.py`, which checks them against the fingerprints (SHA-256) in `src/cutout.py`. Never change a file here: older versions of the
app still download it. A new model gets a new name.

| File | Used by | Made with |
|---|---|---|
| `sam21_tiny_896_encoder_2.onnx`, `sam21_tiny_896_decoder.onnx` | the current version: cutting the item out | `tools/export_cutout.py` |
| `sam21_tiny_896_encoder.onnx` | nothing any more: with ONNX Runtime 1.24.4 it sometimes gave garbage. `_2` holds the same weights | |
| `depth_anything_3_small_392_8bit.onnx` | the current version: the form of plain items | `tools/export_depth.py` |

Both models are under the Apache License 2.0 (see `LICENSE`).

- **SAM 2.1 tiny**, copyright Meta Platforms, Inc. Original: https://huggingface.co/facebook/sam2.1-hiera-tiny.
  Changed: converted to ONNX for pictures of 896 x 896 pixels, weights of the encoder stored in 8 bits.
- **Depth Anything 3 Small**, copyright ByteDance Ltd. and/or its affiliates. Original: https://huggingface.co/depth-anything/DA3-SMALL.
  Changed: converted to ONNX for 4 photos with known cameras, weights stored in 8 and 16 bits.
