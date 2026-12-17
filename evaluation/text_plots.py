"""Small text charts, so the curves show in the terminal of `docker run` with no display."""

import numpy as np

MARKS = "*o+x#@%&"


def line_chart(series, title, width=56, height=10):
    """series: {name: (xs, ys)}. Returns a multi-line string."""
    series = {k: (np.asarray(x, float), np.asarray(y, float)) for k, (x, y) in series.items() if len(x)}
    if not series:
        return f"{title}\n  (no data)"
    xs = np.concatenate([x for x, _ in series.values()])
    ys = np.concatenate([y[~np.isnan(y)] for _, y in series.values()])
    if not len(ys):
        return f"{title}\n  (no data)"
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    if y1 - y0 < 1e-9:
        y0, y1 = y0 - 0.5, y1 + 0.5
    if x1 - x0 < 1e-9:
        x1 = x0 + 1
    grid = [[" "] * width for _ in range(height)]
    for (name, (x, y)), mark in zip(series.items(), MARKS):
        prev = None
        for xi, yi in zip(x, y):
            if np.isnan(yi):
                prev = None
                continue
            c = int(round((xi - x0) / (x1 - x0) * (width - 1)))
            r = height - 1 - int(round((yi - y0) / (y1 - y0) * (height - 1)))
            if prev is not None:
                pc, pr = prev
                steps = max(abs(c - pc), abs(r - pr))
                for s in range(1, steps):
                    cc = pc + round((c - pc) * s / steps)
                    rr = pr + round((r - pr) * s / steps)
                    if grid[rr][cc] == " ":
                        grid[rr][cc] = "."
            grid[r][c] = mark
            prev = (c, r)
    lines = [title]
    for i, row in enumerate(grid):
        label = y1 - (y1 - y0) * i / (height - 1)
        lines.append(f"{label:8.3f} |{''.join(row)}")
    lines.append(" " * 9 + "+" + "-" * width)
    lines.append(" " * 9 + f"{x0:<{width // 2}g}{x1:>{width - width // 2}g}  (epoch)")
    lines.append("  legend: " + "   ".join(f"{m} {n}" for n, m in zip(series, MARKS)))
    return "\n".join(lines)


def table(rows, columns, floatfmt="{:.3f}"):
    """rows: list of dicts. Returns an aligned plain-text table."""

    def fmt(v):
        if isinstance(v, float):
            return "-" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    cells = [[fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(columns)]
    out = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    out += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    return "\n".join(out)


def matrix(m, labels):
    """Confusion matrix as text, rows are true labels and columns predictions."""
    short = [l[:9] for l in labels]
    w = max(9, max(len(s) for s in short))
    head = "true \\ pred".ljust(w + 2) + " ".join(s.rjust(w) for s in short)
    rows = [head] + [s.ljust(w + 2) + " ".join(str(v).rjust(w) for v in row) for s, row in zip(short, m)]
    return "\n".join(rows)
