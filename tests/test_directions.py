"""The store of output directions gives the same rows with and without room (ADR-016)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from aimd.worker.advanced import Directions  # noqa: E402


@pytest.mark.parametrize("room", [0, 40 * 8 * 4, 10**9])
def test_same_rows_whatever_the_room(room):
    table, reads = torch.randn(2, 300, 8), []

    def get(layer, ids):
        reads.append(len(ids))
        return table[layer, ids]

    d = Directions(SimpleNamespace(transcoders=SimpleNamespace(_get_decoder_vectors=get)), room)
    torch.manual_seed(0)
    for i in range(12):
        want = torch.randperm(300)[:20 + i].sort().values
        assert torch.equal(d(i % 2, want), table[i % 2, want])
    kept = sum(len(r) for _, r in d.known.values())
    assert kept * 8 * 4 <= room and (room == 0) == (kept == 0)
    if room == 10**9:
        assert kept == sum(reads), "nothing is read twice"
