"""One training step of own features (ADR-015): on average k features per word, and the same error after the switch to a lowest value."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from aimd.dictionary import train  # noqa: E402


def coder(width=64, d=16):
    torch.manual_seed(0)
    enc = torch.nn.Linear(d, width)
    return SimpleNamespace(encoder=enc, W_dec=torch.nn.Parameter(torch.randn(width, d) / d**0.5), b_dec=torch.nn.Parameter(torch.zeros(d)))


def test_k_is_an_average_and_survives_the_lowest_value():
    c, k = coder(), 4
    x = torch.randn(400, 16) * torch.linspace(0.2, 3, 400)[:, None]  # weak and strong words: exactly k on each would not survive
    y = torch.randn(400, 16)
    missed, aux, used = train.step_loss(c, x, y, k, torch.zeros(64, dtype=torch.bool))
    assert len(used) == 400 * k and float(aux.detach()) == 0
    low = train.lowest_value(c, [x], k)
    acts = c.encoder(x)
    acts = torch.where(acts >= low, acts, 0)  # `low` is the smallest value that still counted
    after = (y - acts @ c.W_dec - c.b_dec).square().sum() / (y - y.mean(0)).square().sum()
    assert float(after.detach()) == pytest.approx(float(missed.detach()), rel=0.02)


def test_only_used_features_learn_unless_they_sleep():
    c = coder()
    x, y = torch.randn(50, 16), torch.randn(50, 16)
    missed, _, used = train.step_loss(c, x, y, 2, torch.zeros(64, dtype=torch.bool))
    missed.backward()
    moved = c.W_dec.grad.abs().sum(1) > 0
    assert set(moved.nonzero().flatten().tolist()) == set(used.tolist()) and len(set(used.tolist())) < 64
    c.W_dec.grad = None
    asleep = ~moved
    _, aux, _ = train.step_loss(c, x, y, 2, asleep)
    aux.backward()
    assert float(aux.detach()) > 0 and not bool((c.W_dec.grad.abs().sum(1) > 0)[moved].any()), "the second loss only teaches sleeping features"
