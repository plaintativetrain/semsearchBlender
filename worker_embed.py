"""Phase 1 stub embedder.

Returns a deterministic L2-normalized 384-dim vector seeded by a hash of the
synthetic document. Phase 2 replaces this with a real ONNX text embedding
model. The L2-normalization here matches the contract of Phase 2 so that
cosine similarity at search time reduces to a single matmul.
"""

from __future__ import annotations

import hashlib

import numpy as np

try:
    from .storage import EMBED_DIM
except ImportError:
    from storage import EMBED_DIM


def _seed_from_text(text: str) -> int:
    digest = hashlib.sha256((text or "").encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def embed_document(synthetic_doc: str) -> np.ndarray:
    seed = _seed_from_text(synthetic_doc) % (2**32 - 1)
    rng = np.random.RandomState(seed)
    v = rng.randn(EMBED_DIM).astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm > 0:
        v /= norm
    return v
