"""Phase 2 text embedder.

Embeds the synthetic asset document with the bundled all-MiniLM-L6-v2 ONNX
model, then mean-pools the token hidden states (using the attention mask)
and L2-normalizes the result. Returns a `[EMBED_DIM]` float32 vector.

The session and tokenizer are loaded lazily on the first call; subsequent
calls reuse them for the lifetime of the worker process.

If `onnxruntime` is unavailable or the model file is missing, this module
re-raises the underlying exception. `worker_main` catches it and writes
`state: "error"` to the shard's status file so the foreground can surface
the failure.
"""

from __future__ import annotations

import numpy as np

try:
    from . import models
    from .storage import EMBED_DIM
except ImportError:  # workers run as scripts, not as a package
    import models  # type: ignore
    from storage import EMBED_DIM  # type: ignore


def _mean_pool(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """`last_hidden`: [batch, seq, hidden]; `attention_mask`: [batch, seq].
    Returns [batch, hidden]."""
    mask = attention_mask.astype(np.float32)[..., None]  # [B, T, 1]
    summed = (last_hidden * mask).sum(axis=1)  # [B, H]
    counts = np.clip(mask.sum(axis=1), 1e-9, None)  # [B, 1]
    return summed / counts


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norm, 1e-12, None)


def embed_document(synthetic_doc: str) -> np.ndarray:
    session, input_names = models.get_text_session()
    tok = models.get_tokenizer()

    input_ids, attention_mask, token_type_ids = tok.encode(synthetic_doc or "")
    ids_arr = np.asarray([input_ids], dtype=np.int64)
    mask_arr = np.asarray([attention_mask], dtype=np.int64)
    types_arr = np.asarray([token_type_ids], dtype=np.int64)

    feed = {}
    for name in input_names:
        if name == "input_ids":
            feed[name] = ids_arr
        elif name == "attention_mask":
            feed[name] = mask_arr
        elif name == "token_type_ids":
            feed[name] = types_arr

    outputs = session.run(None, feed)
    last_hidden = outputs[0]  # [1, T, H]
    if last_hidden.ndim == 2:
        # Some exports include a built-in pooling layer that returns [B, H].
        pooled = last_hidden
    else:
        pooled = _mean_pool(last_hidden, mask_arr)  # [1, H]
    pooled = _l2_normalize(pooled).astype(np.float32, copy=False)
    vec = pooled[0]
    if vec.shape != (EMBED_DIM,):
        raise ValueError(
            f"embedding shape mismatch: got {vec.shape}, expected ({EMBED_DIM},)"
        )
    return vec


def embed_query(text: str) -> np.ndarray:
    """Identical post-processing to `embed_document` — sentence-transformer
    models embed queries and documents into the same space."""
    return embed_document(text)
