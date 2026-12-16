#!/usr/bin/env python3
"""Export a pretrained PARSeq model to split ONNX graphs for C++ (ONNX Runtime).

Why split? ``PARSeq.forward`` (strhub/models/parseq/model.py) contains a Python
autoregressive loop with a data-dependent EOS early-break and a refinement
loop driven by ``argmax``. Tracing that as one graph bakes in the example's
path. Instead this script exports three fixed-shape graphs (dynamic batch):

  encoder.onnx   : image [N,3,H,W] float32          -> memory [N,S,D]
  decoder_ar.onnx: tgt   [N,26] int64, memory        -> logits [N,26,V]
  decoder_refine.onnx: tgt [N,26] int64, memory      -> logits [N,26,V]

The C++ side then mirrors ``split_forward_torch`` below exactly:

  memory = encoder(image)
  tgt = [BOS, PAD, PAD, ...]                     # length max_label_length+1
  for i in 0..25:                                # AR greedy decoding
      logits = decoder_ar(tgt, memory)
      tgt[i+1] = argmax(logits[:, i])            # token i predicts tgt[i+1]
  for _ in range(refine_iters):                  # 1 for pretrained PARSeq
      tgt = [BOS, argmax(logits[:, :-1])]
      logits = decoder_refine(tgt, memory)

Notes:
  * ``decoder_ar`` runs the full-length causal decode instead of the
    step-wise single-query decode in model.py. This is equivalent: with the
    causal mask, logits at position i cannot attend to content after i, so
    the PAD tokens after the filled prefix do not affect position i.
  * ``decoder_refine`` builds the cloze mask (triu(...,1) with triu(...,2)
    cleared, applied to both streams -- matching the aliased-mask behaviour
    in model.py) and the beyond-EOS padding mask internally.
  * Preprocessing in C++ must match SceneTextDataModule.get_transform:
    bicubic resize to (H, W), /255, then (x - 0.5) / 0.5.
  * Postprocessing: argmax over V=95 classes, truncate at EOS id 0, map
    id-1 into the charset in configs/charset/94_full.yaml.

Usage:
  .venv/bin/pip install onnx==1.16.2 onnxruntime==1.19.2   # export/check deps
  .venv/bin/python export_parseq_onnx.py --experiment parseq-tiny   # single variant only
  .venv/bin/python export_parseq_onnx.py            # all PARSeq variants -> parsed_onnx/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from strhub.data.module import SceneTextDataModule
from strhub.models.utils import create_model

# Fixed sequence length for the exported decoder graphs: max_label_length + 1
# (the +1 is for [EOS]). Pretrained PARSeq: 25 + 1 = 26 (see configs/main.yaml).


class EncoderWrapper(nn.Module):
    """image [N,3,H,W] -> memory [N,S,D]."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model.encode(image)


class ArDecoderWrapper(nn.Module):
    """Full-length causal decode: tgt [N,L] + memory -> logits [N,L,V].

    Logits at position i depend only on tgt[:i+1] due to the causal mask,
    so the C++ loop can read position i at each AR step.
    """

    def __init__(self, model: nn.Module, num_steps: int) -> None:
        super().__init__()
        self.model = model
        mask = torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        out = self.model.decode(tgt, memory, tgt_mask=self.causal_mask, tgt_query_mask=self.causal_mask)
        return self.model.head(out)


class RefineDecoderWrapper(nn.Module):
    """One cloze-mask refinement decode: tgt [N,L] + memory -> logits [N,L,V].

    Replicates the refinement pass in model.py: the cloze mask (causal mask
    with offsets >= 2 unmasked) is used for both streams, and content at or
    after the first [EOS] token is padding-masked.
    """

    def __init__(self, model: nn.Module, num_steps: int, eos_id: int) -> None:
        super().__init__()
        self.model = model
        self.eos_id = eos_id
        mask = torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool), 1)
        mask[torch.triu(torch.ones(num_steps, num_steps, dtype=torch.bool), 2)] = 0
        self.register_buffer("cloze_mask", mask)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        tgt_padding_mask = (tgt == self.eos_id).to(torch.int32).cumsum(-1) > 0
        out = self.model.decode(
            tgt,
            memory,
            tgt_mask=self.cloze_mask,
            tgt_padding_mask=tgt_padding_mask,
            tgt_query_mask=self.cloze_mask,
        )
        return self.model.head(out)


def load_system(experiment: str):
    system = create_model(experiment, pretrained=True)
    system.eval()
    return system


def split_forward_torch(core: nn.Module, ar_decoder: nn.Module, refine_decoder: nn.Module,
                        tokenizer, images: torch.Tensor) -> torch.Tensor:
    """Reference split inference in PyTorch; mirrors the C++ loop step for step."""
    num_steps = core.max_label_length + 1
    batch = images.shape[0]
    with torch.no_grad():
        tgt = torch.full((batch, num_steps), tokenizer.pad_id, dtype=torch.long)
        tgt[:, 0] = tokenizer.bos_id
        memory = core.encode(images)
        logits = None
        for i in range(num_steps):
            logits = ar_decoder(tgt, memory)
            if i < num_steps - 1:
                tgt[:, i + 1] = logits[:, i].argmax(-1)
        assert logits is not None
        for _ in range(core.refine_iters):
            bos = torch.full((batch, 1), tokenizer.bos_id, dtype=torch.long)
            tgt = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
            logits = refine_decoder(tgt, memory)
        return logits


def decode_labels(system, logits: torch.Tensor) -> list:
    labels, _ = system.tokenizer.decode(logits.softmax(-1))
    return labels


def max_diff_upto_eos(a: np.ndarray, b: np.ndarray, eos_id: int) -> float:
    """Max |a-b| over positions up to and including the first EOS in `a` (per sample)."""
    n = min(a.shape[0], b.shape[0])
    worst = 0.0
    for k in range(n):
        ids = a[k].argmax(-1)
        hits = np.nonzero(ids == eos_id)[0]
        end = int(hits[0]) + 1 if len(hits) else min(a.shape[1], b.shape[1])
        end = min(end, a.shape[1], b.shape[1])
        if end:
            worst = max(worst, float(np.abs(a[k, :end] - b[k, :end]).max()))
    return worst


def export_wrapper(wrapper, args, path: Path, input_names, output_names, dynamic_axes, opset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        import onnx

        onnx.checker.check_model(str(path))
        checked = "onnx-checker OK"
    except ImportError:
        checked = "onnx package missing (checker skipped)"
    except Exception as exc:  # noqa: BLE001 - surface any checker failure
        raise RuntimeError(f"ONNX checker failed for {path}: {exc}") from exc
    print(f"  {path}  ({path.stat().st_size / 1e6:.1f} MB, {checked})")


def ort_split_forward(paths, images: np.ndarray, bos_id: int, pad_id: int,
                      num_steps: int, refine_iters: int) -> np.ndarray:
    """Mirror split_forward_torch using ONNX Runtime sessions (the C++ algorithm)."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for the parity check. Install: pip install onnxruntime"
        ) from exc
    opts = ort.SessionOptions()
    providers = ["CPUExecutionProvider"]
    enc = ort.InferenceSession(str(paths["encoder"]), sess_options=opts, providers=providers)
    dec_ar = ort.InferenceSession(str(paths["decoder_ar"]), sess_options=opts, providers=providers)
    dec_ref = ort.InferenceSession(str(paths["decoder_refine"]), sess_options=opts, providers=providers)

    memory = enc.run(None, {"image": images})[0]
    tgt = np.full((images.shape[0], num_steps), pad_id, dtype=np.int64)
    tgt[:, 0] = bos_id
    logits = None
    for i in range(num_steps):
        logits = dec_ar.run(None, {"tgt": tgt, "memory": memory})[0]
        if i < num_steps - 1:
            tgt[:, i + 1] = logits[:, i].argmax(-1)
    assert logits is not None
    for _ in range(refine_iters):
        refined_in = np.concatenate(
            [np.full((images.shape[0], 1), bos_id, dtype=np.int64), logits[:, :-1].argmax(-1)], axis=1
        )
        logits = dec_ref.run(None, {"tgt": refined_in.astype(np.int64), "memory": memory})[0]
    return logits


PARSEQ_VARIANTS = ("parseq", "parseq-tiny", "parseq-patch16-224")


def load_images(paths, img_size) -> torch.Tensor:
    transform = SceneTextDataModule.get_transform(tuple(img_size))
    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        tensors.append(transform(img))
    return torch.stack(tensors)


def export_one(experiment: str, out_dir: Path, image_paths, opset: int, no_check: bool) -> int:
    print(f"\n=== {experiment} -> {out_dir} ===")

    print(f"Loading pretrained '{experiment}' (local strhub code, cached/downloaded weights)...")
    system = load_system(experiment)
    core = system.model
    if not getattr(core, "decode_ar", False):
        print(f"FAIL: '{experiment}' has decode_ar=False; this exporter assumes AR decoding.", file=sys.stderr)
        return 2
    try:
        img_size = tuple(system.hparams.img_size)
    except Exception:
        img_size = tuple(core.encoder.img_size)  # timm VisionTransformer attribute
    num_steps = core.max_label_length + 1
    tokenizer = system.tokenizer
    print(f"  img_size (H,W)={img_size}, max_label_length={core.max_label_length}, steps={num_steps}, "
          f"refine_iters={core.refine_iters}, vocab={core.head.out_features}")

    encoder = EncoderWrapper(core).eval()
    dec_ar = ArDecoderWrapper(core, num_steps).eval()
    dec_ref = RefineDecoderWrapper(core, num_steps, tokenizer.eos_id).eval()

    dummy_image = torch.zeros(1, 3, img_size[0], img_size[1])
    with torch.no_grad():
        dummy_memory = encoder(dummy_image)
    dummy_tgt = torch.full((1, num_steps), tokenizer.pad_id, dtype=torch.long)
    dummy_tgt[:, 0] = tokenizer.bos_id

    paths = {
        "encoder": out_dir / "encoder.onnx",
        "decoder_ar": out_dir / "decoder_ar.onnx",
        "decoder_refine": out_dir / "decoder_refine.onnx",
    }
    print(f"Exporting to {out_dir} (opset {opset})...")
    export_wrapper(encoder, (dummy_image,), paths["encoder"], ["image"], ["memory"],
                   {"image": {0: "batch"}, "memory": {0: "batch"}}, opset)
    export_wrapper(dec_ar, (dummy_tgt, dummy_memory), paths["decoder_ar"], ["tgt", "memory"], ["logits"],
                   {"tgt": {0: "batch"}, "memory": {0: "batch"}, "logits": {0: "batch"}}, opset)
    export_wrapper(dec_ref, (dummy_tgt, dummy_memory), paths["decoder_refine"], ["tgt", "memory"], ["logits"],
                   {"tgt": {0: "batch"}, "memory": {0: "batch"}, "logits": {0: "batch"}}, opset)

    if no_check:
        print("Skipping parity check (--no-check).")
        return 0

    print(f"Parity check on {image_paths}...")
    images = load_images(image_paths, img_size)
    with torch.no_grad():
        full_logits = system.forward(images)
        split_logits = split_forward_torch(core, dec_ar, dec_ref, tokenizer, images)
    ort_logits = ort_split_forward(paths, images.numpy(), tokenizer.bos_id, tokenizer.pad_id,
                                   num_steps, core.refine_iters)

    labels_full = decode_labels(system, full_logits)
    labels_split = decode_labels(system, split_logits)
    labels_ort = decode_labels(system, torch.from_numpy(ort_logits))
    print(f"  PyTorch full : {labels_full}")
    print(f"  PyTorch split: {labels_split}")
    print(f"  ONNX Runtime : {labels_ort}")
    diff_split = max_diff_upto_eos(full_logits.numpy(), split_logits.numpy(), tokenizer.eos_id)
    diff_ort = max_diff_upto_eos(split_logits.numpy(), ort_logits, tokenizer.eos_id)
    print(f"  max|Δlogits| full-vs-split (up to EOS): {diff_split:.2e}")
    print(f"  max|Δlogits| split-vs-ONNX (up to EOS): {diff_ort:.2e}")

    ok = labels_full == labels_split == labels_ort and diff_split < 1e-4 and diff_ort < 1e-3
    if not ok:
        print("FAIL: parity mismatch", file=sys.stderr)
        return 1

    # Dynamic-batch check: batch=2 (duplicate the batch if only one image given).
    batch2 = images if images.shape[0] >= 2 else torch.cat([images, images], dim=0)
    ort2 = ort_split_forward(paths, batch2.numpy(), tokenizer.bos_id, tokenizer.pad_id,
                             num_steps, core.refine_iters)
    labels2 = decode_labels(system, torch.from_numpy(ort2))
    expected2 = labels_ort * 2 if images.shape[0] == 1 else labels_ort
    print(f"  batch={batch2.shape[0]} ONNX labels: {labels2}")
    if labels2 != expected2:
        print("FAIL: dynamic batch mismatch", file=sys.stderr)
        return 1

    print("PASS: labels match, logits within tolerance, dynamic batch OK.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default=None, choices=PARSEQ_VARIANTS,
                        help="single PARSeq variant to export (default: all variants)")
    parser.add_argument("--output-dir", type=Path, default=Path("parseq_onnx"),
                        help="base output directory; each variant goes to output-dir/variant/ (default: parsed_onnx/)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--image", action="append", dest="images", default=None,
                        help="image(s) for the parity check (repeatable). Default: word.png if present, else demo image")
    parser.add_argument("--no-check", action="store_true", help="export only, skip the ONNX Runtime parity check")
    args = parser.parse_args(argv)

    variants = (args.experiment,) if args.experiment else PARSEQ_VARIANTS
    image_paths = args.images or (["word.png"] if Path("word.png").exists() else ["demo_images/ic15_word_26.png"])

    failures = []
    for variant in variants:
        try:
            rc = export_one(variant, args.output_dir / variant, image_paths, args.opset, args.no_check)
        except Exception as exc:
            print(f"FAIL: {variant}: {exc}", file=sys.stderr)
            rc = 1
        if rc != 0:
            failures.append(variant)

    if failures:
        print(f"FAILED variants: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("\nALL PASS: every variant exported and parity-checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
