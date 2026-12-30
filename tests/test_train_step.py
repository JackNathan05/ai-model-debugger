"""The training step of our own features: the gradients are those of plain autograd."""
import torch

from aimd.dictionary.train import Rebuild, strongest


def test_gradients_are_exact():
    g = torch.Generator().manual_seed(0)
    x, target = torch.randn(12, 5, generator=g), torch.randn(12, 6, generator=g)
    row, col = strongest(torch.randn(12, 9, generator=g), 40, 9)
    assert len(row) == 40
    start = [torch.randn(9, 5, generator=g), torch.randn(9, generator=g), torch.randn(9, 6, generator=g)]

    def grads(rebuild):
        w, b, dec = (t.clone().requires_grad_() for t in start)
        (rebuild(w, b, dec) - target).square().sum().backward()
        return [w.grad, b.grad, dec.grad]

    plain = grads(lambda w, b, dec: torch.zeros(12, 6).index_add(0, row, ((x[row] * w[col]).sum(1) + b[col])[:, None] * dec[col]))
    ours = grads(lambda w, b, dec: Rebuild.apply(x, w, b, dec, row, col, (x @ w.T + b)[row, col].detach()))
    for a, c in zip(plain, ours):
        torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-4)


def test_the_strongest_values_are_found():
    pre = torch.relu(torch.randn(320, 50, generator=torch.Generator().manual_seed(1)))
    row, col = strongest(pre, 700, 50)
    assert len(row) == 700 and pre[row, col].min() == pre.flatten().topk(700).values[-1]
    pre[::16] = 9.0  # the sampled words are unlike the rest: the safe value is too high
    assert len(strongest(pre, 7000, 50)[0]) == 7000


def test_one_word_cannot_take_all_features():
    pre = torch.relu(torch.randn(320, 50, generator=torch.Generator().manual_seed(1)))
    pre[7] += 100
    row, col = strongest(pre, 700, 10)
    top = pre.topk(10, dim=1).values.flatten().topk(700).values
    assert int((row == 7).sum()) == 10 and len(row) == 700
    assert torch.equal(pre[row, col].sort().values, top.sort().values)
