# Converting PARSeq to ONNX

This fork exports pretrained PARSeq models to ONNX format for inference in C++ or Python with ONNX Runtime.

## How to Convert

1. Create and activate a Python virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Generate the PyTorch requirements file for your platform (`cpu`, `cu118`, `cu121`, or `rocm5.7`):
```bash
platform=cpu
make torch-${platform}
```

3. Install the project and ONNX export dependencies:
```bash
pip install -r requirements/core.${platform}.txt -e .
pip install onnx==1.16.2 onnxruntime==1.19.2
```

4. Run the export script:
```bash
python export_parseq_onnx.py
```

By default, the script exports all three pretrained variants (`parseq`, `parseq-tiny`, and `parseq-patch16-224`) into `./parseq_onnx/<variant>/`. It also runs an ONNX Runtime parity check against PyTorch for each variant.

### Export Options

- Export a single variant:
```bash
python export_parseq_onnx.py --experiment parseq-tiny
```
- Change the output directory (default: `parseq_onnx`):
```bash
python export_parseq_onnx.py --output-dir ./my_onnx_models
```
- Use custom image(s) for the parity check (repeatable):
```bash
python export_parseq_onnx.py --image demo_images/ic15_word_26.png
```
- Skip the ONNX Runtime parity check:
```bash
python export_parseq_onnx.py --no-check
```
- Set the ONNX opset version (default: `17`):
```bash
python export_parseq_onnx.py --opset 17
```

## Why Split the Model into Three Graphs

`PARSeq.forward` in `strhub/models/parseq/model.py` cannot be traced into one static ONNX graph without losing dynamic decoding behavior:

1. **Autoregressive (AR) loop with early exit:** `PARSeq.forward` runs a Python loop over token positions and exits early when all samples in the batch emit `[EOS]`. Tracing that loop into one graph bakes in the example image's path and sequence length.
2. **Refinement loop driven by `argmax`:** After AR decoding, `PARSeq.forward` computes `argmax` on the logits and feeds the predicted tokens into one or more refinement passes.
3. **Different attention masks per stage:** The AR pass uses a causal mask, while the refinement pass uses a cloze mask and a dynamic `[EOS]` padding mask.

To keep decoding exact across arbitrary inputs and batch sizes, `export_parseq_onnx.py` splits the model into three fixed-shape graphs with a dynamic batch dimension `N`. For pretrained PARSeq, `max_label_length` is `25`, so the sequence length is `26` (`max_label_length + 1` for `[EOS]`), and the vocabulary size `V` is `95`.

### 1. `encoder.onnx`

- **Inputs:** `image` (`[N, 3, H, W]`, `float32`)
- **Outputs:** `memory` (`[N, S, D]`, `float32`)

Runs the Vision Transformer (ViT) encoder once per image to produce visual feature embeddings (`memory`). Keeping the encoder separate avoids re-running the backbone during each decoding step.

### 2. `decoder_ar.onnx`

- **Inputs:** `tgt` (`[N, 26]`, `int64`), `memory` (`[N, S, D]`, `float32`)
- **Outputs:** `logits` (`[N, 26, 95]`, `float32`)

Runs one full-length causal decode step using a fixed upper-triangular `causal_mask`. Because position `i` cannot attend to positions after `i`, trailing `[PAD]` tokens do not affect the output at position `i`. This produces the same logits as the step-wise single-query loop in `strhub/models/parseq/model.py` while keeping tensor shapes static.

### 3. `decoder_refine.onnx`

- **Inputs:** `tgt` (`[N, 26]`, `int64`), `memory` (`[N, S, D]`, `float32`)
- **Outputs:** `logits` (`[N, 26, 95]`, `float32`)

Runs one iterative cloze refinement pass. Internally, it builds the `cloze_mask` (a causal mask with offsets `>= 2` unmasked) and masks out tokens at or after the first `[EOS]` token.

## Runtime Inference Flow

Your C++ or ONNX Runtime pipeline must execute the three graphs in sequence, matching `split_forward_torch` and `ort_split_forward` in `export_parseq_onnx.py`:

1. **Preprocess:** Resize the RGB image with bicubic interpolation to `(H, W)`, divide pixel values by `255.0`, and normalize with `(x - 0.5) / 0.5`.
2. **Encode:** Run `encoder.onnx` once on `image` to get `memory`.
3. **AR decode:** Initialize `tgt` of shape `[N, 26]` with `[BOS]` at index `0` and `[PAD]` elsewhere. For `i` from `0` to `25`:
   - Run `decoder_ar.onnx` with `(tgt, memory)` to get `logits`.
   - If `i < 25`, set `tgt[:, i + 1] = argmax(logits[:, i])`.
4. **Refine:** Repeat `refine_iters` times (`1` for pretrained PARSeq):
   - Build `tgt = [BOS, argmax(logits[:, :-1])]`.
   - Run `decoder_refine.onnx` with `(tgt, memory)` to update `logits`.
5. **Postprocess:** Take `argmax` over `V = 95` classes, truncate at `[EOS]` (id `0`), and map `id - 1` to the character set in `configs/charset/94_full.yaml`.
