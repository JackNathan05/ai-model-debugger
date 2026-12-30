"""Log-odds, in which independent effects add up better than in probabilities (ADR-016)."""

from __future__ import annotations

import math


def words_of(pieces: list[str], first: int = 0) -> list[tuple[str, list[int]]]:
    """The words of a prompt, split at spaces, with the pieces that make up each. Pieces before ``first`` (a start marker) belong to none."""
    out: list[tuple[str, list[int]]] = []
    fresh = True
    for i, piece in enumerate(pieces):
        if i < first:
            continue
        if piece.strip():
            if fresh or piece[0].isspace():
                out.append((piece.strip(), [i]))
            else:
                out[-1] = (out[-1][0] + piece.rstrip(), [*out[-1][1], i])
        fresh = not piece.strip() or piece[-1].isspace()
    return out


def log_odds(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def share_kept(full: float, empty: float, now: float) -> float | None:
    """Of the answer's log-odds that all features together give, the share that is still there. None when they give less than 1: too little to divide by."""
    all_of_it = log_odds(full) - log_odds(empty)
    return None if all_of_it < 1.0 else (log_odds(now) - log_odds(empty)) / all_of_it


def extra(base: float, a: float, b: float, both: float) -> tuple[float, float]:
    """What both do beyond adding up: in log-odds, and as the difference that makes to the answer's probability."""
    expected = log_odds(a) + log_odds(b) - log_odds(base)
    p = 1 / (1 + math.exp(-expected))
    return log_odds(both) - expected, both - p
