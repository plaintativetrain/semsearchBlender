"""GPT-2 byte-level BPE detokenizer (decode-only).

For ViT-GPT2 image captioning we only ever need to convert generated token
IDs back into text — we never tokenize an input prompt, because the decoder
always starts from a fixed `<|endoftext|>` BOS. So this module skips the
encode-side BPE merge logic entirely and ships only:

    1. The {token_id → token_string} mapping, parsed from `tokenizer.json`.
    2. GPT-2's byte-to-unicode mapping inverted, so we can decode the raw
       byte stream back to UTF-8 (GPT-2 BPE is *byte-level*: every literal
       byte in the source is mapped to a unique printable Unicode char).

This is ~80 lines and avoids pulling the Rust-backed `tokenizers` wheel.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List


# ---------------------------------------------------------------------------
# Byte-level mapping (reference: openai/gpt-2/src/encoder.py)
# ---------------------------------------------------------------------------


def _bytes_to_unicode() -> Dict[int, str]:
    """Build the canonical GPT-2 byte → unicode-char mapping. Every printable
    ASCII byte and printable Latin-1 byte maps to itself; the remaining
    "weird" bytes (control chars, whitespace, etc.) get mapped into the
    256+ Unicode range so they're representable as printable strings."""
    bs: List[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs: List[int] = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _unicode_to_bytes() -> Dict[str, int]:
    return {v: k for k, v in _bytes_to_unicode().items()}


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class GPT2Decoder:
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        model = data.get("model") or {}
        vocab = model.get("vocab")
        if vocab is None:
            raise ValueError(f"tokenizer.json at {tokenizer_json_path} has no model.vocab")

        # `vocab` may be either {token: id} (BPE) or [[token, score], ...].
        if isinstance(vocab, dict):
            self.id_to_token: Dict[int, str] = {int(i): str(t) for t, i in vocab.items()}
        elif isinstance(vocab, list):
            self.id_to_token = {i: str(item[0]) for i, item in enumerate(vocab) if item}
        else:
            raise ValueError(
                f"unexpected vocab type in {tokenizer_json_path}: {type(vocab)}"
            )

        self.byte_decoder = _unicode_to_bytes()

        # Special tokens. ViT-GPT2 uses GPT-2's `<|endoftext|>` (id 50256) for
        # both BOS and EOS.
        added = data.get("added_tokens") or []
        bos_id = eos_id = None
        for tok in added:
            content = tok.get("content")
            if content == "<|endoftext|>":
                bos_id = eos_id = int(tok["id"])
        if bos_id is None:
            # Fall back to vocab lookup
            for token_str, idx in self._token_to_id_iter():
                if token_str == "<|endoftext|>":
                    bos_id = eos_id = idx
                    break
        if bos_id is None:
            bos_id = eos_id = 50256  # GPT-2 default
        self.bos_id = bos_id
        self.eos_id = eos_id

    def _token_to_id_iter(self) -> Iterable:
        for tid, tok in self.id_to_token.items():
            yield tok, tid

    def decode(self, token_ids: Iterable[int]) -> str:
        """Map a sequence of GPT-2 token IDs back to UTF-8 text. Stops at
        the first EOS token. Returns an empty string if every token is
        special / unknown."""
        unicode_chars = []
        for raw_id in token_ids:
            tid = int(raw_id)
            if tid == self.eos_id:
                break
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue
            # Token strings are unicode strings of byte-mapped chars; we
            # collect them all, then decode as one byte stream.
            unicode_chars.append(tok)

        if not unicode_chars:
            return ""

        text = "".join(unicode_chars)
        try:
            byte_seq = bytes(self.byte_decoder.get(ch, ord(ch) & 0xFF) for ch in text)
        except (KeyError, ValueError):
            return ""
        return byte_seq.decode("utf-8", errors="replace").strip()
