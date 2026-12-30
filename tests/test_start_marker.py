"""Gemma and Llama always read the start marker first, also for a chat text (found while preparing the trial of ADR-019)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from aimd.worker.runtime import always_start  # noqa: E402

WORDS = {"<bos>": 2, "<turn>": 5, "a": 7}


def test_every_text_gets_one_start_marker():
    tok = SimpleNamespace(bos_token_id=2, all_special_ids=[2, 5])
    tok_call = lambda text, add_special_tokens: SimpleNamespace(input_ids=[WORDS[w] for w in text.split()])  # noqa: E731

    class Tok(SimpleNamespace):
        __call__ = staticmethod(tok_call)

    model = SimpleNamespace(tokenizer=Tok(**vars(tok)), ensure_tokenized=lambda x: list(x))
    always_start(model)
    assert model.ensure_tokenized("a") == [2, 7]
    assert model.ensure_tokenized("<turn> a") == [2, 5, 7]
    assert model.ensure_tokenized("<bos> <turn> a") == [2, 5, 7]
    assert model.ensure_tokenized([5, 7]) == [5, 7], "tokens given as numbers are used as they are"
