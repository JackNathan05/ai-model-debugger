"""Matching features of two sets by when they fire (ADR-017 decision 2)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aimd.dictionary.match import LEAST, Reader, cut, match, word_of_piece  # noqa: E402


def test_pieces_are_lined_up_by_the_words_of_the_text():
    text = "The capital  of France."
    whole = [(0, 3), (3, 11), (11, 13), (13, 15), (15, 22), (22, 23)]
    small = [(0, 2), (2, 3), (3, 4), (4, 7), (7, 11), (11, 12), (12, 15), (15, 23)]
    assert word_of_piece(text, whole).tolist() == [0, 1, -1, 2, 3, 3]
    assert word_of_piece(text, small).tolist() == [0, 0, -1, 1, 1, -1, 2, 3]
    assert word_of_piece("   ", [(0, 3)]).tolist() == [-1]
    assert cut(["one two three", "a b", "x y  z w"], 4, per_text=2) == ["one two", "a b"]


def reader(values: torch.Tensor, n_layers: int) -> Reader:
    """A reader over known values [word, feature], the features spread over the layers."""
    r = object.__new__(Reader)
    r.width, r.n_layers, r.n_words = values.shape[1] // n_layers, n_layers, len(values)
    r.model = type("M", (), {"cfg": type("C", (), {"device": "cpu"})})

    def firing(layer: int, only=None):
        part = values[:, layer * r.width:(layer + 1) * r.width]
        part = part if only is None else part[:, only]
        for start in (0, len(values) // 2):
            w, f = part[start:start + len(values) // 2].nonzero(as_tuple=True)
            yield w + start, f, part[w + start, f]

    r.firing = firing
    return r


@pytest.fixture
def known():
    rng = torch.Generator().manual_seed(0)
    a = torch.rand(4000, 8, generator=rng) * (torch.rand(4000, 8, generator=rng) < 0.05)
    b = torch.rand(4000, 12, generator=rng) * (torch.rand(4000, 12, generator=rng) < 0.05)
    b[:, 7] = a[:, 2] * 3  # the same feature at another strength
    b[:, 9] = a[:, 4] + 0.3 * b[:, 9]
    a[:, 5] = a[:, 4] * (torch.rand(4000, generator=rng) < 0.8)  # a worse twin of 4: B's partner prefers 4
    a[LEAST - 1:, 6] = 0
    return a, b


def test_correlations_are_exact(known):
    a, b = known
    top, who = reader(b, 3).best(a)
    exact = np.corrcoef(a.T.numpy(), b.T.numpy())[:8, 8:]
    live = [i for i in range(8) if i != 6]
    assert np.allclose(top.numpy()[live], exact.max(1)[live], atol=1e-4)
    assert [4 * la + f for la, f in who][2] == 7 and who[4] == (2, 1)
    assert torch.equal(reader(a, 2).values([(1, 0), (0, 2)]), a[:, [4, 2]])


@pytest.mark.parametrize("kind", ["relu", "jump", "topk"])
def test_only_the_asked_features_gives_the_same_values(kind):
    from circuit_tracer.transcoder.activation_functions import JumpReLU, TopK

    rng = torch.Generator().manual_seed(1)
    act = {"relu": torch.nn.functional.relu, "jump": JumpReLU(torch.rand(40, generator=rng)), "topk": TopK(5)}[kind]
    t = type("T", (), {"W_enc": torch.randn(40, 6, generator=rng), "b_enc": torch.randn(40, generator=rng) * 0.1, "activation_function": staticmethod(act)})()
    r = object.__new__(Reader)
    r.width, r.n_layers, r.n_words, r.inputs = 40, 1, 100, {0: torch.randn(150, 6, generator=rng)}
    r.at = torch.arange(150) * 100 // 150  # some words have two pieces
    r.model = type("M", (), {"cfg": type("C", (), {"device": "cpu"}), "transcoders": [t]})
    every = torch.zeros(100, 40)
    for word, feature, value in r.firing(0):
        every[word, feature] = value
    assert (every > 0).any()
    assert torch.allclose(r.values([(0, 31), (0, 3), (0, 17)]), every[:, [31, 3, 17]], atol=1e-5)


def test_a_match_needs_the_best_partner_on_both_sides(known):
    a, b = known
    ra, rb, asked = reader(a, 2), reader(b, 3), [(i // 4, i % 4) for i in range(8)]
    mine = ra.values(asked)
    first, mixed = rb.best(mine), rb.best(torch.cat([mine.roll(17 * i, 0) for i in range(1, 126)], 1))[0]
    rows = match(asked, mine, first, mixed, ra.best(rb.values(first[1])))
    assert [r["matched"] for r in rows] == [i in (2, 4) for i in range(8)], rows
    assert "better partner" in rows[5]["why_not"] and "are needed" in rows[6]["why_not"] and "mixed-up" in rows[0]["why_not"]
    itself = ra.best(mine)
    assert all(r["matched"] for i, r in enumerate(match(asked, mine, itself, mixed, ra.best(ra.values(itself[1])))) if i != 6)
