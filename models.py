"""ONNX text-embedding model lifecycle.

Used by both the foreground (query embedding) and worker subprocesses
(synthetic-doc embedding). The model is downloaded once into a user-writable
data directory and shared across runs.

Model: `Xenova/all-MiniLM-L6-v2` ONNX export with int8 quantization.
- 384-dim sentence embedding (after mean-pooling + L2 normalize)
- ~25 MB on disk
- ~30-80 ms per inference on CPU for short docs (a few hundred tokens)

The download path uses `bpy.utils.user_resource('DATAFILES', ...)` rather
than the extension dir, because installed extensions are not guaranteed to
be writable on all platforms. This also means the model survives addon
re-installs.

If `onnxruntime` is not installed, `get_text_session()` raises
`OnnxRuntimeMissing` — the foreground catches it and surfaces a banner;
workers exit with `state: "error"` and a clear message in the log.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

# Public constants ---------------------------------------------------------

MODEL_ID = "minilm-l6-v2-q"
EMBED_DIM = 384

# Files we download. Both come from the Xenova ONNX mirror so the tokenizer
# vocabulary matches the ONNX export's training vocabulary.
_REPO = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
MODEL_FILE = "model_quantized.onnx"
TOKENIZER_FILE = "tokenizer.json"
MODEL_URL = f"{_REPO}/onnx/{MODEL_FILE}"
TOKENIZER_URL = f"{_REPO}/{TOKENIZER_FILE}"

# Approximate sizes shown in the UI before a download starts.
APPROX_TOTAL_MB = 25


# ---------------------------------------------------------------------------
# Vision captioning model (Phase 3, optional)
# ---------------------------------------------------------------------------
#
# `Xenova/vit-gpt2-image-captioning` ships split into encoder and decoder
# ONNX files. We use the int8-quantized variants to keep the download in
# the ~80 MB range. Inference flow:
#   1. ViT-base/16 image encoder → encoder_hidden_states [1, 197, 768]
#   2. GPT-2 decoder, autoregressive greedy decode, max ~16 tokens
#   3. GPT-2 BPE detokenize → caption string
#
# The model is fine-tuned on COCO so captions tend to read like
# "a chair sitting in a room" — good enough as an extra signal in the
# synthetic doc, even when the wording isn't 3D-asset-specific.
VISION_MODEL_ID = "vit-gpt2-coco-q"
VISION_APPROX_TOTAL_MB = 90

_VIT_REPO = "https://huggingface.co/Xenova/vit-gpt2-image-captioning/resolve/main"
VISION_ENCODER_FILE = "encoder_model_quantized.onnx"
VISION_DECODER_FILE = "decoder_model_quantized.onnx"
VISION_TOKENIZER_FILE = "tokenizer.json"
VISION_ENCODER_URL = f"{_VIT_REPO}/onnx/{VISION_ENCODER_FILE}"
VISION_DECODER_URL = f"{_VIT_REPO}/onnx/{VISION_DECODER_FILE}"
VISION_TOKENIZER_URL = f"{_VIT_REPO}/{VISION_TOKENIZER_FILE}"

# ImageNet preprocessing constants — ViT was trained with these.
VIT_INPUT_SIZE = 224
VIT_PIXEL_MEAN = (0.485, 0.456, 0.406)
VIT_PIXEL_STD = (0.229, 0.224, 0.225)
VIT_MAX_NEW_TOKENS = 16


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class OnnxRuntimeMissing(RuntimeError):
    pass


class ModelMissing(FileNotFoundError):
    pass


class DownloadCancelled(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def models_dir() -> str:
    """User-writable directory where downloaded model files live. Created
    on first call. Stable across addon reinstalls."""
    import bpy  # local import — also lets workers run without blocking on bpy

    base = bpy.utils.user_resource("DATAFILES", path="semsearch", create=True)
    out = os.path.join(base, "models")
    os.makedirs(out, exist_ok=True)
    return out


def vision_models_dir() -> str:
    """Sibling directory for vision-captioning model files. Kept separate
    from the text-embedding model files so the user can enable / disable
    vision without re-downloading the embedding model."""
    out = os.path.join(models_dir(), "vit-gpt2")
    os.makedirs(out, exist_ok=True)
    return out


def model_path() -> str:
    return os.path.join(models_dir(), MODEL_FILE)


def tokenizer_path() -> str:
    return os.path.join(models_dir(), TOKENIZER_FILE)


def vision_encoder_path() -> str:
    return os.path.join(vision_models_dir(), VISION_ENCODER_FILE)


def vision_decoder_path() -> str:
    return os.path.join(vision_models_dir(), VISION_DECODER_FILE)


def vision_tokenizer_path() -> str:
    return os.path.join(vision_models_dir(), VISION_TOKENIZER_FILE)


def is_model_present() -> bool:
    mp = model_path()
    tp = tokenizer_path()
    return (
        os.path.isfile(mp)
        and os.path.getsize(mp) > 1024
        and os.path.isfile(tp)
        and os.path.getsize(tp) > 100
    )


def is_vision_model_present() -> bool:
    ep = vision_encoder_path()
    dp = vision_decoder_path()
    tp = vision_tokenizer_path()
    return (
        os.path.isfile(ep)
        and os.path.getsize(ep) > 1024
        and os.path.isfile(dp)
        and os.path.getsize(dp) > 1024
        and os.path.isfile(tp)
        and os.path.getsize(tp) > 100
    )


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


@dataclass
class DownloadProgress:
    file_index: int
    file_count: int
    file_name: str
    bytes_done: int
    bytes_total: int


def _download_with_progress(
    url: str,
    dest: str,
    *,
    file_index: int,
    file_count: int,
    progress_cb: Optional[Callable[[DownloadProgress], bool]] = None,
) -> None:
    """Stream `url` to `dest` (atomic via tmp + rename). Calls `progress_cb`
    every ~256 KB; if it returns True, the download is aborted and
    `DownloadCancelled` is raised."""
    tmp = dest + ".part"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            done = 0
            chunk_size = 64 * 1024
            with open(tmp, "wb") as fh:
                last_report = 0
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if progress_cb is not None and (done - last_report) >= 256 * 1024:
                        last_report = done
                        cancelled = bool(
                            progress_cb(
                                DownloadProgress(
                                    file_index=file_index,
                                    file_count=file_count,
                                    file_name=os.path.basename(dest),
                                    bytes_done=done,
                                    bytes_total=total,
                                )
                            )
                        )
                        if cancelled:
                            raise DownloadCancelled(f"download of {os.path.basename(dest)} cancelled")
            if progress_cb is not None:
                progress_cb(
                    DownloadProgress(
                        file_index=file_index,
                        file_count=file_count,
                        file_name=os.path.basename(dest),
                        bytes_done=done,
                        bytes_total=total or done,
                    )
                )
        os.replace(tmp, dest)
    except DownloadCancelled:
        try:
            if os.path.isfile(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    except (urllib.error.URLError, OSError) as exc:
        try:
            if os.path.isfile(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError(f"download failed for {url}: {exc}") from exc


def download_all(
    progress_cb: Optional[Callable[[DownloadProgress], bool]] = None,
    *,
    force: bool = False,
) -> None:
    """Download every required file if missing. Idempotent. Raises
    `DownloadCancelled` or `RuntimeError` on failure."""
    targets = [
        (MODEL_URL, model_path()),
        (TOKENIZER_URL, tokenizer_path()),
    ]
    needed = [(url, dest) for (url, dest) in targets if force or not _file_ok(dest)]
    if not needed:
        return
    for i, (url, dest) in enumerate(needed):
        _download_with_progress(
            url,
            dest,
            file_index=i,
            file_count=len(needed),
            progress_cb=progress_cb,
        )


def download_vision_all(
    progress_cb: Optional[Callable[[DownloadProgress], bool]] = None,
    *,
    force: bool = False,
) -> None:
    """Download the captioning model files. ~90 MB across encoder, decoder,
    and tokenizer.json."""
    targets = [
        (VISION_ENCODER_URL, vision_encoder_path()),
        (VISION_DECODER_URL, vision_decoder_path()),
        (VISION_TOKENIZER_URL, vision_tokenizer_path()),
    ]
    needed = [(url, dest) for (url, dest) in targets if force or not _file_ok(dest)]
    if not needed:
        return
    for i, (url, dest) in enumerate(needed):
        _download_with_progress(
            url,
            dest,
            file_index=i,
            file_count=len(needed),
            progress_cb=progress_cb,
        )


def _file_ok(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 1024


# ---------------------------------------------------------------------------
# ONNXRuntime session (singleton per process)
# ---------------------------------------------------------------------------


_session = None  # type: ignore
_session_path = None  # type: ignore
_input_names: Tuple[str, ...] = ()


def _import_onnxruntime():
    try:
        import onnxruntime as ort  # type: ignore

        return ort
    except ImportError as exc:
        raise OnnxRuntimeMissing(
            "onnxruntime is not installed in Blender's Python. "
            "For development, install it via Blender's bundled Python, e.g.\n"
            "    <blender>/<version>/python/bin/python3 -m pip install onnxruntime"
        ) from exc


def get_text_session():
    """Return (session, input_names). Lazy-loads the ONNX model on first call.
    Raises `OnnxRuntimeMissing` if onnxruntime is unavailable, or
    `ModelMissing` if the model file hasn't been downloaded yet."""
    global _session, _session_path, _input_names

    mp = model_path()
    if not os.path.isfile(mp):
        raise ModelMissing(f"text embedding model not found at {mp}")

    if _session is not None and _session_path == mp:
        return _session, _input_names

    ort = _import_onnxruntime()
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.log_severity_level = 3  # warnings + errors only

    _session = ort.InferenceSession(
        mp,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    _session_path = mp
    _input_names = tuple(inp.name for inp in _session.get_inputs())
    return _session, _input_names


def reset_session() -> None:
    """Drop the cached session — useful after a forced re-download."""
    global _session, _session_path, _input_names
    _session = None
    _session_path = None
    _input_names = ()


# ---------------------------------------------------------------------------
# Vision sessions (singletons per process)
# ---------------------------------------------------------------------------


_vision_encoder = None  # type: ignore
_vision_encoder_inputs: Tuple[str, ...] = ()
_vision_decoder = None  # type: ignore
_vision_decoder_inputs: Tuple[str, ...] = ()


def _build_session(model_file: str):
    ort = _import_onnxruntime()
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.log_severity_level = 3
    return ort.InferenceSession(
        model_file,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def get_vision_encoder_session():
    """Return (session, input_names) for the ViT image encoder."""
    global _vision_encoder, _vision_encoder_inputs
    ep = vision_encoder_path()
    if not os.path.isfile(ep):
        raise ModelMissing(f"vision encoder model not found at {ep}")
    if _vision_encoder is None:
        _vision_encoder = _build_session(ep)
        _vision_encoder_inputs = tuple(inp.name for inp in _vision_encoder.get_inputs())
    return _vision_encoder, _vision_encoder_inputs


def get_vision_decoder_session():
    """Return (session, input_names) for the GPT-2 captioning decoder."""
    global _vision_decoder, _vision_decoder_inputs
    dp = vision_decoder_path()
    if not os.path.isfile(dp):
        raise ModelMissing(f"vision decoder model not found at {dp}")
    if _vision_decoder is None:
        _vision_decoder = _build_session(dp)
        _vision_decoder_inputs = tuple(inp.name for inp in _vision_decoder.get_inputs())
    return _vision_decoder, _vision_decoder_inputs


def reset_vision_sessions() -> None:
    global _vision_encoder, _vision_encoder_inputs, _vision_decoder, _vision_decoder_inputs
    global _vision_tokenizer
    _vision_encoder = None
    _vision_encoder_inputs = ()
    _vision_decoder = None
    _vision_decoder_inputs = ()
    _vision_tokenizer = None


# ---------------------------------------------------------------------------
# Tokenizer (singleton)
# ---------------------------------------------------------------------------


_tokenizer = None  # type: ignore
_vision_tokenizer = None  # type: ignore


def get_tokenizer():
    """Return the lazily-loaded WordPiece tokenizer. Raises `ModelMissing`
    if the tokenizer file hasn't been downloaded."""
    global _tokenizer
    tp = tokenizer_path()
    if not os.path.isfile(tp):
        raise ModelMissing(f"tokenizer file not found at {tp}")
    if _tokenizer is None:
        try:
            from . import tokenizer as _tk
        except ImportError:
            import tokenizer as _tk  # type: ignore
        _tokenizer = _tk.load_tokenizer(models_dir())
    return _tokenizer


def get_vision_tokenizer():
    """Return the lazily-loaded GPT-2 detokenizer used by the captioner.
    Raises `ModelMissing` if the vision tokenizer file isn't on disk."""
    global _vision_tokenizer
    tp = vision_tokenizer_path()
    if not os.path.isfile(tp):
        raise ModelMissing(f"vision tokenizer file not found at {tp}")
    if _vision_tokenizer is None:
        try:
            from . import gpt2_decoder as _gd
        except ImportError:
            import gpt2_decoder as _gd  # type: ignore
        _vision_tokenizer = _gd.GPT2Decoder(tp)
    return _vision_tokenizer
