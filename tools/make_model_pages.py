#!/usr/bin/env python3
"""Everything the pages say of the quantization, from docs/quantization.json: the section "Quality" of README.md, docs/quantization.md, and docs/img/experts-*.svg and quality-*.svg.
Standard library only. make_model_pages.py --check changes nothing and ends with 1 if a page does not say what the file says."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": dict(surface="#fcfcfb", ink="#1a1a19", ink2="#5c5b56", grid="#e4e3df", bar="#2a78d6", soft="#9cc1ec"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#34332f", bar="#3987e5", soft="#24507f")}
d = json.loads((ROOT / "docs/quantization.json").read_text())
x, q = d["experts"], d["quality"]
OWED = "@QUALITY@"
KINDS = {"legal": "Legal questions and answers", "statute": "Statutes", "reasoning": "Reasoning", "prose": "Prose", "source": "Source code", "long": "One long text",
         "think": "Worked solutions, thinking on", "worked": "Worked solutions, thinking off"}


def text(x, y, s, size, fill, anchor="start", weight="normal"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def frame(height, label, title, line, th, body):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" viewBox="0 0 880 {height}" role="img" aria-label="{label}">',
                      f'<rect width="880" height="{height}" fill="{th["surface"]}"/>', text(24, 34, title, 18, th["ink"], weight="600"), text(24, 57, line, 13, th["ink2"]), *body, "</svg>"]) + "\n"


def experts_chart(th):
    """How many of the 15,360 experts have which form."""
    rows = [("DeepSeek's own 4-bit form", x["official"], th["bar"])] + [(f"EXL3, {a} and {b} bits" if a != b else f"EXL3, {a} bits", n, th["soft"])
            for w, n in sorted(x["widths"].items(), reverse=True) for a, b in [w.split("/")]]
    top, out = max(n for _, n, _ in rows), []
    for i, (name, n, fill) in enumerate(rows):
        y, w = 80 + 34 * i, max(2, 500 * n / top)
        out += [text(228, y + 16, name, 13, th["ink"], "end"), f'<path d="M240,{y} H{240 + w - min(4, w / 2):.1f} q{min(4, w / 2):.1f},0 {min(4, w / 2):.1f},4 V{y + 18} q0,4 -{min(4, w / 2):.1f},4 H240 Z" fill="{fill}"/>',
                text(248 + w, y + 16, f"{n:,} ({100 * n / x['all']:.0f} %)" if n >= 0.01 * x["all"] else f"{n:,}", 13, th["ink"])]
    out.append(text(24, 80 + 34 * len(rows) + 20, "The first number of a width is for the two matrices that read the input, the second for the one that writes the output.", 11, th["ink2"]))
    return frame(80 + 34 * len(rows) + 36, "How many of the 15,360 routed experts are kept in the original 4-bit form and how many are in EXL3 at each width",
                 "What the 15,360 routed experts are stored as", "Chosen by how often public text asks for an expert and by what a smaller form would lose", th, out)


def quality_chart(th):
    """Dots, not bars: the axis does not begin at 0."""
    rows = [(KINDS[k["kind"]], k["same_pct"]) for k in q["kinds"]]
    itself, low = q["itself"]["same_pct"], min(90, int(min(v for _, v in rows)) // 2 * 2)
    at, end, out = lambda v: 240 + 580 * (v - low) / (100 - low), 88 + 34 * len(rows), []
    for v in range(low, 101, 2):
        out += [f'<line x1="{at(v):.1f}" x2="{at(v):.1f}" y1="84" y2="{end}" stroke="{th["grid"]}"/>', text(at(v), end + 17, f"{v} %", 11, th["ink2"], "middle")]
    out += [f'<line x1="{at(itself):.1f}" x2="{at(itself):.1f}" y1="84" y2="{end}" stroke="{th["ink2"]}" stroke-dasharray="4 4"/>', text(at(itself), 78, f"the full model with itself, {itself:.1f} %", 11, th["ink2"], "middle")]
    for i, (name, v) in enumerate(rows):
        y = 105 + 34 * i
        out += [text(228, y + 4, name, 13, th["ink"], "end"), f'<circle cx="{at(v):.1f}" cy="{y}" r="6" fill="{th["bar"]}"/>', text(at(v) - 12, y + 4, f"{v:.1f} %", 13, th["ink"], "end")]
    return frame(end + 34, "How often the quantized model and the full model choose the same next token, by kind of text", "Same next token as the full model",
                 f"{q['positions']:,} positions of public text", th, out)


def picture(name, alt, base):
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{base}/{name}-dark.svg">\n'
            f'  <img alt="{alt}" src="{base}/{name}-light.svg" width="880">\n</picture>')


def quality(base):
    """The part that this repository's pages and the model's page share."""
    if q is None:
        return OWED
    row = lambda k: f'| {KINDS[k["kind"]]} | {k["positions"]:,} | {k["same_pct"]:.1f} % | {k["clear_pct"]:.2f} % | {k["kl"]:.3f} |'
    return f"""{picture("quality", "How often the quantized model and the full model choose the same next token, by kind of text", base)}

| Text | Positions | Same first choice | Clear miss | KL divergence |
|---|---:|---:|---:|---:|
""" + "\n".join(map(row, q["kinds"])) + f"""
| **Mean of the kinds** | {q["positions"]:,} | {q["mean"]["same_pct"]:.1f} % | {q["mean"]["clear_pct"]:.2f} % | {q["mean"]["kl"]:.3f} |
""" + "\n".join(map(row, q["worked"])) + f"""

**How to read it.** Both models read the same public text, {q["texts"]} texts, and say at every position how likely each next token is. *Same first choice*: both put the same token first. *Clear miss*: the
full model was sure (its first token at least 2.7 times as likely as its second) and the quantized one chose another. *KL divergence*: how far the two sets of chances lie apart; 0 is the same.
On {q["itself"]["texts"]} texts ({q["itself"]["positions"]:,} positions) the full model agrees with itself on {q["itself"]["same_pct"]:.1f} %, KL {q["itself"]["kl"]:.3f}, when a few more words stand behind the text and its rows are therefore shared out otherwise.
The last two rows are 40 solutions in law, mathematics and code; they are not in the mean.{held_back()}"""


def held_back():
    """What our own rule had against this version; nothing where it had nothing."""
    if not (h := q.get("held_back")):
        return ""
    a, b, w = h["that"], h["mean"], lambda r: f'{r["gap"]:+.4f}, 95 % interval {r["low"]:+.4f} to {r["high"]:+.4f}'
    return f"""

**One kind of text came out farther.** Compared with an earlier, unpublished version of this release, one of the eight rows, *{KINDS[h["kind"]]}*, lies a little farther from the full model ({w(a)}), while for the mean of the
six kinds no difference could be shown ({w(b)}). By our own rule, written before the measurement, that one row would have held this version back; we publish it by a decision made afterwards ({h["date"]}).{" " + h["more"] if h["more"] else ""}"""


LIMITS = """**What the comparison does not show.** The full model is the same engine with every routed expert in DeepSeek's own 4-bit form, on twelve cards. It ran
without the two shortcuts that can change an answer here, `VLLM_V41_LAST_ROWS` and `VLLM_V41_INDEX_BLOCKS`; the second one works only in the long text. Attention, shared experts, Engram tables and drafter
are the same converted files in both, so what those conversions lose against DeepSeek's checkpoint is not in these figures. The texts are under 2,048 tokens, but one of about 50,000. It measures closeness, not
how good an answer is: no benchmark set was run."""
short = f"""## Quality

{x["official"]:,} of the {x["all"]:,} routed experts are the original ones; the other {x["exl3"]:,} are compressed to {x["bits"]:.1f} bits a weight on average, the ones that matter more kept wider. We
compared the result with the same model with every expert in its original form.

{quality("docs/img")}

{LIMITS}

How the experts were made and chosen: [docs/quantization.md](docs/quantization.md).

"""
page = f"""# The quantization

DeepSeek-V4.1-Flash-1214 has {x["all"]:,} routed experts, 384 in each of 40 layers; they are nearly all of the model. DeepSeek publishes them in a 4-bit form (MXFP4, 4.25 bits a weight). In that form they
do not fit eight cards of 32 GB. So a part keeps it, and the others are encoded in [EXL3](https://github.com/turboderp-org/exllamav3), a denser format.

{picture("experts", "How many of the 15,360 routed experts are kept in the original 4-bit form and how many are in EXL3 at each width", "img")}

| Experts | Form | Where from |
|---:|---|---|
| {x["official"]:,} | the original 4-bit values, nothing rounded | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), by way of [LibertAIDAI's pack](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) |
| {x["ours"]:,} | EXL3, 2 to 4 bits | encoded by us from the original values with exllamav3 1.7.4, fitted to public text |
| {x["avifenesh"]:,} | EXL3, 2 to 4 bits | [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) |

- **Which expert gets which form.** We counted on public text how often an expert is asked for and how much it adds, and measured what each smaller form of it loses. The memory of each card went to the experts
  where it takes away the most harm. Legal text counted most, because that is what the machine is for.
- **What a width costs.** Against the same expert at 3 bits, 2 bits have 3.9 times the squared error and 4 bits a quarter of it (ten experts).
- **Our own encodings.** At the same widths their squared error is about 30 % lower than Avifenesh's, on text they were not fitted to: 0.63 to 0.66 of it on legal text, 0.73 on prose and source
  code, 0.77 on science, which we never fitted to, 0.96 on reasoning (2,000 experts of layers 0 to 19).

The programs, the settings and the list of texts: [`convert/experts`](../convert/experts/). Everything else in the model: [RUNNING.md](../RUNNING.md#the-weights).

## Quality against the full model

{quality("img")}

{LIMITS}
"""


def swap(whole, begin, end, new):
    a = whole.index(begin)
    return whole[:a] + new + whole[whole.index(end, a):]


if __name__ == "__main__":
    pages = {"README.md": swap((ROOT / "README.md").read_text(), "## Quality\n", "## Limits\n", short), "docs/quantization.md": page}
    for name, th in THEMES.items():
        pages[f"docs/img/experts-{name}.svg"] = experts_chart(th)
        if q is not None:
            pages[f"docs/img/quality-{name}.svg"] = quality_chart(th)
    if "--check" in sys.argv:
        if wrong := [p for p, new in pages.items() if not (ROOT / p).is_file() or (ROOT / p).read_text() != new]:
            sys.exit(f"not what docs/quantization.json says: {wrong}; run tools/make_model_pages.py")
    else:
        for p, new in pages.items():
            (ROOT / p).write_text(new)
