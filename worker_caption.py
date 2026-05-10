"""Phase 3 vision captioner.

Runs the bundled `Xenova/vit-gpt2-image-captioning` ONNX model against an
asset's preview thumbnail and returns a short natural-language caption.
The caption is added to the synthetic document under the `Visual:` field
(see `worker_doc.build_document`), giving the text embedding model an
extra source of signal beyond the structural fingerprints.

This module loads ONNX sessions lazily on first call. Workers that don't
opt into captioning never pay the load cost.

Inference flow:
    1. RGBA preview pixels (uint8) → drop alpha → resize to 224×224 → ImageNet-normalize → CHW → [1,3,224,224]
    2. ViT-base/16 image encoder → encoder_hidden_states [1, 197, 768]
    3. GPT-2 decoder, greedy autoregressive generation, max 16 tokens
    4. GPT-2 BPE detokenize → caption string

The decoder runs without KV-cache for simplicity. ~16 forward passes per
asset; ~500-800 ms total per asset on CPU including the encoder. Workers
parallelise across 4 processes by default so the wall-clock cost is
indexing-time / 4.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from . import models
except ImportError:  # workers run as scripts, not as a package
    import models  # type: ignore


def _resize_nearest(arr: np.ndarray, target: int) -> np.ndarray:
    """Nearest-neighbour resize from [H, W, C] uint8 to [target, target, C].
    Captions are tolerant to mild interpolation artifacts; we avoid bilinear
    to keep the worker dependency-light (no scipy / no Pillow)."""
    h, w = arr.shape[:2]
    if h == target and w == target:
        return arr
    y_idx = (np.arange(target, dtype=np.int64) * h // target).clip(0, h - 1)
    x_idx = (np.arange(target, dtype=np.int64) * w // target).clip(0, w - 1)
    return arr[y_idx[:, None], x_idx[None, :]]


def _preprocess(rgba: bytes, width: int, height: int) -> np.ndarray:
    """Turn raw RGBA preview bytes into a `[1, 3, 224, 224]` float32 tensor
    matching ViT's training preprocessing (ImageNet mean/std, 0-1 range)."""
    arr = np.frombuffer(rgba, dtype=np.uint8).reshape(height, width, 4)
    rgb = arr[:, :, :3]  # drop alpha; captioner doesn't use it

    rgb = _resize_nearest(rgb, models.VIT_INPUT_SIZE)

    f = rgb.astype(np.float32) / 255.0
    mean = np.asarray(models.VIT_PIXEL_MEAN, dtype=np.float32)
    std = np.asarray(models.VIT_PIXEL_STD, dtype=np.float32)
    f = (f - mean) / std

    # HWC → CHW, add batch dim
    chw = np.transpose(f, (2, 0, 1))
    return chw[np.newaxis, ...].astype(np.float32, copy=False)


def _greedy_decode(
    encoder_hidden_states: np.ndarray,
    *,
    max_new_tokens: int,
) -> str:
    decoder, dec_inputs = models.get_vision_decoder_session()
    tok = models.get_vision_tokenizer()

    bos_id = tok.bos_id
    eos_id = tok.eos_id

    input_ids = np.array([[bos_id]], dtype=np.int64)
    generated_ids = []

    encoder_input_name = "encoder_hidden_states"
    decoder_input_ids_name = "input_ids"
    if "decoder_input_ids" in dec_inputs:
        decoder_input_ids_name = "decoder_input_ids"

    # Some Xenova decoders also want an attention mask for the decoder
    # input; we build one full-of-ones if asked. The encoder side has
    # 197 fixed tokens for ViT-base/16 (1 CLS + 14*14 patches).
    needs_decoder_mask = "decoder_attention_mask" in dec_inputs
    needs_encoder_mask = "encoder_attention_mask" in dec_inputs

    for _ in range(max_new_tokens):
        feed = {}
        for name in dec_inputs:
            if name == encoder_input_name:
                feed[name] = encoder_hidden_states
            elif name == decoder_input_ids_name:
                feed[name] = input_ids
            elif needs_decoder_mask and name == "decoder_attention_mask":
                feed[name] = np.ones_like(input_ids, dtype=np.int64)
            elif needs_encoder_mask and name == "encoder_attention_mask":
                feed[name] = np.ones(
                    (1, encoder_hidden_states.shape[1]), dtype=np.int64
                )

        outputs = decoder.run(None, feed)
        logits = outputs[0]  # [1, T, vocab]
        if logits.ndim != 3:
            break
        next_id = int(np.argmax(logits[0, -1, :]))
        if next_id == eos_id:
            break
        generated_ids.append(next_id)
        input_ids = np.concatenate(
            [input_ids, np.array([[next_id]], dtype=np.int64)], axis=1
        )

    return tok.decode(generated_ids)


def _caption_log(msg: str) -> None:
    """Route through worker_main's diagnostic logger when this module is
    imported as a sibling of `worker_main`. Falls back to plain stdout
    otherwise (e.g. when imported under tests)."""
    try:
        import worker_main as _wm  # type: ignore

        _wm._log(f"caption: {msg}")
    except Exception:
        print(f"[caption] {msg}", flush=True)


def caption_preview(rgba: bytes, width: int, height: int) -> str:
    """Generate a natural-language caption for the given preview pixels.
    Returns an empty string if pixels are missing, the model isn't on disk,
    or anything in the inference pipeline fails. The caller (`worker_main`)
    treats an empty string as "no visual signal" and still writes the row."""
    if not rgba or width <= 0 or height <= 0:
        _caption_log(f"early-return: empty rgba or zero dim ({width}x{height})")
        return ""

    expected = width * height * 4
    if len(rgba) != expected:
        _caption_log(
            f"pixel buffer length mismatch ({len(rgba)} vs expected {expected})"
        )
        return ""

    try:
        pixel_values = _preprocess(rgba, width, height)
    except Exception as exc:
        _caption_log(f"preprocess failed: {type(exc).__name__}: {exc}")
        return ""

    try:
        _caption_log("calling encoder.run()")
        encoder, enc_inputs = models.get_vision_encoder_session()
        feed = {enc_inputs[0]: pixel_values}
        enc_out = encoder.run(None, feed)
        encoder_hidden_states = enc_out[0]  # [1, 197, 768] for ViT-base/16
        _caption_log(f"encoder.run() ok, ehs.shape={encoder_hidden_states.shape}")
    except Exception as exc:
        _caption_log(f"encoder.run failed: {type(exc).__name__}: {exc}")
        return ""

    try:
        _caption_log("calling _greedy_decode()")
        out = _greedy_decode(
            encoder_hidden_states,
            max_new_tokens=models.VIT_MAX_NEW_TOKENS,
        )
        _caption_log(f"_greedy_decode() ok, caption_len={len(out)}")
        return out
    except Exception as exc:
        _caption_log(f"_greedy_decode failed: {type(exc).__name__}: {exc}")
        return ""
