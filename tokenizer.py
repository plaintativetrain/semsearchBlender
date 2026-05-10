"""Pure-Python BERT WordPiece tokenizer.

Avoids pulling in HuggingFace `transformers` or the `tokenizers` Rust wheel —
the embedding model we ship (all-MiniLM-L6-v2) uses a vanilla `bert-base-uncased`
WordPiece vocabulary, and the encoding rules are short enough to reimplement.

Compatibility notes:
    - Vocab can be loaded from a HuggingFace `tokenizer.json` (preferred:
      Xenova/all-MiniLM-L6-v2 ships this) or a plain `vocab.txt` (one token
      per line).
    - Lowercasing + accent stripping (NFD-decompose then drop combining marks)
      matches `BertTokenizer(do_lower_case=True, strip_accents=True)`.
    - Punctuation is split from word characters at the basic-tokenize stage,
    - WordPiece is greedy longest-match with `##` continuation prefix.
    - For sentence-encoder models, sequences shorter than `model_max_length`
      do NOT need attention-mask padding for batch=1 inference; we still
      build the mask because the ONNX export expects it.
"""

from __future__ import annotations

import json
import os
import unicodedata
from typing import Dict, List, Tuple

DEFAULT_MAX_LEN = 256
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")


class WordPieceTokenizer:
    def __init__(
        self,
        vocab: Dict[str, int],
        *,
        do_lower_case: bool = True,
        max_seq_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        self.vocab = vocab
        self.do_lower_case = do_lower_case
        self.max_seq_len = max_seq_len

        self.unk_id = vocab.get("[UNK]", 100)
        self.cls_id = vocab.get("[CLS]", 101)
        self.sep_id = vocab.get("[SEP]", 102)
        self.pad_id = vocab.get("[PAD]", 0)

    # -- text normalization ---------------------------------------------------

    @staticmethod
    def _strip_accents(text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        # Treat ASCII punctuation explicitly to match BERT's behaviour, plus
        # everything Unicode-classified as punctuation.
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    @staticmethod
    def _is_whitespace(ch: str) -> bool:
        if ch in (" ", "\t", "\n", "\r"):
            return True
        return unicodedata.category(ch) == "Zs"

    @staticmethod
    def _is_control(ch: str) -> bool:
        if ch in ("\t", "\n", "\r"):
            return False
        return unicodedata.category(ch).startswith("C")

    def _basic_tokenize(self, text: str) -> List[str]:
        text = self._strip_accents(text)
        if self.do_lower_case:
            text = text.lower()
        # Strip control chars and normalise whitespace
        cleaned: List[str] = []
        for ch in text:
            if self._is_control(ch):
                continue
            if self._is_whitespace(ch):
                cleaned.append(" ")
            else:
                cleaned.append(ch)
        text = "".join(cleaned).strip()
        if not text:
            return []

        tokens: List[str] = []
        for word in text.split():
            current = ""
            for ch in word:
                if self._is_punctuation(ch):
                    if current:
                        tokens.append(current)
                        current = ""
                    tokens.append(ch)
                else:
                    current += ch
            if current:
                tokens.append(current)
        return tokens

    def _wordpiece(self, token: str) -> List[int]:
        # Greedy longest-match WordPiece. `##` denotes continuation pieces.
        if token in self.vocab:
            return [self.vocab[token]]
        ids: List[int] = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            cur_id = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    cur_id = self.vocab[substr]
                    break
                end -= 1
            if cur_id is None:
                return [self.unk_id]
            ids.append(cur_id)
            start = end
        return ids

    # -- public api -----------------------------------------------------------

    def encode(self, text: str) -> Tuple[List[int], List[int], List[int]]:
        """Return (input_ids, attention_mask, token_type_ids), each padded to
        the actual encoded length (no padding to max_seq_len for single
        inference)."""
        words = self._basic_tokenize(text or "")
        ids: List[int] = [self.cls_id]
        for word in words:
            for piece_id in self._wordpiece(word):
                if len(ids) >= self.max_seq_len - 1:
                    break
                ids.append(piece_id)
            if len(ids) >= self.max_seq_len - 1:
                break
        ids.append(self.sep_id)

        attention_mask = [1] * len(ids)
        token_type_ids = [0] * len(ids)
        return ids, attention_mask, token_type_ids


# ---------------------------------------------------------------------------
# Vocab loading
# ---------------------------------------------------------------------------


def load_vocab_from_tokenizer_json(path: str) -> Dict[str, int]:
    """Parse the `model.vocab` field out of a HuggingFace fast-tokenizer file.
    Works for the Xenova/all-MiniLM-L6-v2 tokenizer.json, which ships a
    WordPiece model with the vocab as either a list of [token, score] pairs
    or a {token: id} mapping."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    model = data.get("model") or {}
    vocab = model.get("vocab")
    if vocab is None:
        raise ValueError(f"tokenizer.json at {path} has no model.vocab")
    if isinstance(vocab, dict):
        return {str(tok): int(idx) for tok, idx in vocab.items()}
    # Pair-list form: [[token, score], ...] — index = list position.
    if isinstance(vocab, list):
        return {str(item[0]): i for i, item in enumerate(vocab) if item}
    raise ValueError(f"tokenizer.json at {path} has unexpected vocab type {type(vocab)}")


def load_vocab_from_txt(path: str) -> Dict[str, int]:
    """Parse a one-token-per-line vocab.txt (BertTokenizer format)."""
    vocab: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            tok = line.rstrip("\n")
            if tok:
                vocab[tok] = i
    return vocab


def load_tokenizer(model_dir: str, *, max_seq_len: int = DEFAULT_MAX_LEN) -> WordPieceTokenizer:
    """Auto-detect tokenizer.json or vocab.txt in `model_dir`."""
    tj = os.path.join(model_dir, "tokenizer.json")
    vt = os.path.join(model_dir, "vocab.txt")
    if os.path.isfile(tj):
        vocab = load_vocab_from_tokenizer_json(tj)
    elif os.path.isfile(vt):
        vocab = load_vocab_from_txt(vt)
    else:
        raise FileNotFoundError(
            f"No tokenizer file in {model_dir}; expected tokenizer.json or vocab.txt"
        )
    return WordPieceTokenizer(vocab, max_seq_len=max_seq_len)
