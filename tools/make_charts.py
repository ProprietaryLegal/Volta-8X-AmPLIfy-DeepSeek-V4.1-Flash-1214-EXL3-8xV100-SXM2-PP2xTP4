#!/usr/bin/env python3
"""Draw docs/img/speed-{light,dark}.svg from docs/speed.json (standard library only)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": dict(surface="#fcfcfb", ink="#1a1a19", ink2="#5c5b56", grid="#e4e3df", final="#2a78d6", plain="#eb6834"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", final="#3987e5", plain="#d95926")}


def bar(x, y, w, base, fill):
    r = 4
    return (f'<path d="M{x:.1f},{base} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{base} Z" fill="{fill}"/>')


def chart(d, th):
    top, base = 118, 318
    t = lambda x, y, s, size, fill, a="start", w="normal": (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{a}" '
        f'font-weight="{w}">{s}</text>')
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="396" viewBox="0 0 880 396" role="img" '
           'aria-label="Seconds to the first token by prompt length, and writing speed, before and after the new kernels">',
           f'<rect width="880" height="396" fill="{th["surface"]}"/>',
           t(24, 34, "DeepSeek-V4.1-Flash-1214 on eight V100s: one request", 18, th["ink"], w="600"),
           t(24, 57, "The same build and cards with the settings of this repository off and on", 13, th["ink2"])]
    for x, k, name in ((690, "plain", "Settings off"), (786, "final", "Settings on")):
        out += [f'<rect x="{x}" y="48" width="10" height="10" rx="2" fill="{th[k]}"/>', t(x + 15, 57, name, 12, th["ink2"])]
    reads = [(r["prompt"].replace("about ", "≈"), r["plain"]["first_token_mean_s"], r["final"]["first_token_mean_s"]) for r in d["cold_reads"]]
    names = ("1,024 tokens", "a follow-up", "≈128K")
    write = [(n, r["plain"]["mean_tok_s"], r["final"]["mean_tok_s"]) for n, r in zip(names, d["writing"])]
    for px, pw, title, rows, step, hi, foot in (
            (60, 440, "Seconds to the first token (lower is better)", reads, 25, 115, "prompt read cold, tokens"),
            (580, 276, "Writing, tokens per second (higher is better)", write, 50, 172, "writing after")):
        y = lambda v: base - (base - top) * v / hi
        out.append(t(px - 36, top - 18, title, 13, th["ink"], w="600"))
        for v in range(0, int(hi) + 1, step):
            out += [f'<line x1="{px}" x2="{px + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{th["grid"]}"/>',
                    t(px - 7, y(v) + 4, f"{v}", 11, th["ink2"], "end")]
        slot = pw / len(rows)
        for i, (name, a, b) in enumerate(rows):
            mid = px + slot * (i + .5)
            for x, v, k in ((mid - 25, a, "plain"), (mid + 1, b, "final")):
                out += [bar(x, y(v), 24, base, th[k]), t(x + 12, y(v) - 5, f"{v:.0f}", 11, th["ink"], "middle")]
            out.append(t(mid, base + 18, name, 11, th["ink2"], "middle"))
        out.append(t(px + pw / 2, base + 38, foot, 11, th["ink2"], "middle"))
    out.append(t(24, 384, "2026-12-21, 185 W a card, greedy. 61,440, 94,208 and ≈252K: one run a setting; the rest: mean of two. "
                 "Every number: docs/measurements.md", 10.5, th["ink2"]))
    return "\n".join(out + ["</svg>"]) + "\n"


d = json.loads((ROOT / "docs/speed.json").read_text())
for name, th in THEMES.items():
    (ROOT / f"docs/img/speed-{name}.svg").write_text(chart(d, th))
