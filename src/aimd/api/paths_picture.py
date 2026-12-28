"""A picture of a graph's main paths, for reports (ADR-012 decision 4). Plain SVG without scripts or outside files."""

from __future__ import annotations

import html
from dataclasses import dataclass, field

BOX_W, BOX_H, GAP_X, GAP_Y, PAD = 164, 34, 16, 40, 14


@dataclass
class PathPicture:
    """nodes: id -> (row, column, name, description). Rows are layers; columns are words of the prompt."""

    title: str
    nodes: dict[str, tuple[int, int, str, str]] = field(default_factory=dict)
    edges: dict[tuple[str, str], float | None] = field(default_factory=dict)

    BOTTOM = -1
    TOP = 10**6


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "\u2026"


def draw(p: PathPicture) -> str:
    e = lambda s: html.escape("".join(c for c in str(s) if c == "\t" or ord(c) >= 32), quote=True)  # noqa: E731
    rows = sorted({n[0] for n in p.nodes.values()}, reverse=True)  # the output first, so at the top
    cells: dict[tuple[int, int], list[str]] = {}
    for node_id, n in sorted(p.nodes.items(), key=lambda x: (x[1][:2], x[0])):
        cells.setdefault(n[:2], []).append(node_id)
    x, left = PAD, {}
    for col in sorted({n[1] for n in p.nodes.values()}):
        left[col] = x
        x += max(len(v) for (_, c), v in cells.items() if c == col) * (BOX_W + GAP_X)
    width, height = x - GAP_X + PAD, 2 * PAD + len(rows) * (BOX_H + GAP_Y) - GAP_Y
    at = {node_id: (left[col] + i * (BOX_W + GAP_X), PAD + rows.index(row) * (BOX_H + GAP_Y))
          for (row, col), ids in cells.items() for i, node_id in enumerate(ids)}
    most = max((abs(w) for w in p.edges.values() if w), default=1.0)
    out = [f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" aria-label="{e(p.title)}" '
           'font-family="Segoe UI, Helvetica, Arial, sans-serif">']
    for (a, b), w in p.edges.items():
        (x1, y1), (x2, y2) = at[a], at[b]
        w = w or 0.0
        style = 'stroke="#2b6cb0"' if w >= 0 else 'stroke="#c05621" stroke-dasharray="6 4"'
        out.append(f'<line x1="{x1 + BOX_W / 2:.0f}" y1="{y1:.0f}" x2="{x2 + BOX_W / 2:.0f}" y2="{y2 + BOX_H:.0f}" {style} '
                   f'stroke-width="{1 + 4 * abs(w) / most:.1f}" opacity="0.75"><title>{w:+.3f}</title></line>')
    for node_id, (row, _, name, about) in p.nodes.items():
        bx, by = at[node_id]
        fill, edge = ("#e4f5ea", "#4a9466") if row == p.BOTTOM else ("#fdf1dc", "#b7791f") if row == p.TOP else ("#e6eefb", "#5a7fc0")
        out.append(f'<g><title>{e(name)}{e(": " + about) if about else ""}</title><rect x="{bx}" y="{by}" width="{BOX_W}" height="{BOX_H}" rx="5" '
                   f'fill="{fill}" stroke="{edge}"/>'
                   f'<text x="{bx + BOX_W / 2:.0f}" y="{by + (14 if about else 21)}" font-size="11" font-weight="600" text-anchor="middle" fill="#1d2330">'
                   f'{e(_short(name, 27))}</text>'
                   + (f'<text x="{bx + BOX_W / 2:.0f}" y="{by + 27}" font-size="10" text-anchor="middle" fill="#3b4352">{e(_short(about, 30))}</text>' if about else "")
                   + "</g>")
    return "".join(out) + "</svg>"
