"""Find features by meaning: a small embedding model over their descriptions (ADR-007 decision 8).

Everything runs on this machine's CPU, so searches are not sent anywhere. The model is downloaded
once, on request, at a pinned revision, and checked against its published checksum:

    pip install -e ".[search]"
    python -m aimd.dictionary.search --download

Only features that have a description can be found.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from aimd.dictionary import DEFAULT_DICTIONARY_DIR
from aimd.dictionary.store import DictionaryStore

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# File on Hugging Face -> SHA-256.
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
MODEL_DIR = DEFAULT_DICTIONARY_DIR.parent / "models" / "all-MiniLM-L6-v2" / REVISION[:12]
# Similarity below this is not shown. Measured on 6 descriptions and 14 questions (2026-12-24): matches
# scored 0.36 or more, unrelated ones 0.27 or less. Provisional, like the other cut-offs in ADR-007.
MIN_SCORE = 0.30
MAX_TOKENS = 256  # the length the model was made for


class SearchUnavailable(RuntimeError):
    """The model or its runtime is not installed on this machine."""


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> np.ndarray: ...  # one unit vector per text


def download(directory: Path = MODEL_DIR) -> None:
    for name, sha in FILES.items():
        path = directory / Path(name).name
        if path.exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        digest = hashlib.sha256()
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != sha:
            part.unlink()
            raise RuntimeError(f"{name} does not match its checksum, so it was discarded. Try again.")
        os.replace(part, path)
        print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


class MiniLM:
    """all-MiniLM-L6-v2 through onnxruntime: mean of the token vectors, scaled to length 1."""

    def __init__(self, directory: Path = MODEL_DIR):
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise SearchUnavailable(f"the Python package '{exc.name}' is not installed") from None
        if not all((directory / Path(n).name).exists() for n in FILES):
            raise SearchUnavailable("the search model has not been downloaded")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            enc = self.tokenizer.encode_batch(texts[i:i + 32])
            ids, mask, types = (np.array([getattr(e, a) for e in enc], dtype=np.int64)
                                for a in ("ids", "attention_mask", "type_ids"))
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0]
            mean = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.concatenate(out)


class DescriptionSearch:
    """Ranks described features against a question. Vectors are kept in memory, by text."""

    def __init__(self, make: Callable[[], Embedder] = MiniLM):
        self._make = make
        self._embed: Embedder | None = None
        self._vectors: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _get(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._embed is None:
                self._embed = self._make()
            new = [t for t in dict.fromkeys(texts) if t not in self._vectors]
            if new:
                self._vectors.update(zip(new, self._embed(new)))
            return np.stack([self._vectors[t] for t in texts])

    def _query(self, text: str) -> np.ndarray:
        with self._lock:
            if self._embed is None:
                self._embed = self._make()
            return self._embed([text])[0]

    def __call__(self, store: DictionaryStore, query: str, limit: int = 10) -> list[tuple[float, dict[str, Any]]]:
        """(similarity, description) for the best matches, most similar first; nothing below MIN_SCORE. The short label and the
        full text are compared separately and the better one counts: long explanations dilute a match."""
        q = self._query(query)
        labels = store.all_labels()
        if not labels:
            return []
        short = self._get([r["label"] for r in labels]) @ q
        full = self._get([f"{r['label']}. {r.get('explanation') or ''}".strip() for r in labels]) @ q
        scores = np.maximum(short, full)
        return [(float(scores[i]), labels[i]) for i in np.argsort(-scores, kind="stable")[:limit]
                if scores[i] >= MIN_SCORE]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", required=True, help=f"download {MODEL_ID} (90 MB)")
    ap.parse_args()
    download()


if __name__ == "__main__":
    main()
