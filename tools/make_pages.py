#!/usr/bin/env python3
"""Every published figure from docs/speed.json: the speed and memory part of README.md, docs/measurements.md, and docs/img/speed-{light,dark}.svg. Standard library only.
make_pages.py --check changes nothing and ends with 1 if a page does not say what the file says."""
import json, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": dict(surface="#fcfcfb", ink="#1a1a19", ink2="#5c5b56", grid="#d5d4cf", bar="#2a78d6"),
          "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#4a4944", bar="#3987e5")}
d = json.loads((ROOT / "docs/speed.json").read_text())
c, reads, turns, writing, chats, full = (d[k] for k in ("conditions", "reads", "turns", "writing", "chats", "four_full_slots"))
watts, memory = c["power_w_by_stage"], c["memory_clock_mhz_by_stage"]
opening = d["follow_up_chat_read"]  # the read of the chat that the follow-ups go on in
KINDS = {"prose": "Prose", "legal": "Law", "code": "Code", "reasoning": "Reasoning", "all": "All four"}
CONTEXTS = sorted({w["context"] for w in writing})
power = f"{watts[0]} W a card" if watts[0] == watts[1] else f"{watts[0]} W on the first four cards, {watts[1]} W on the other four"
hbm = f"{memory[0]:,} MHz on all eight cards" if memory[0] == memory[1] else f"{memory[0]:,} MHz on the first four cards, {memory[1]:,} on the other four"
stock = " (stock is 877)" if 877 not in memory else ""
seconds = lambda v: f"{v:.1f} s" if v >= 10 else f"{v:.2f} s"
wrote = lambda n, t, kind="all": next(w for w in writing if (w["context"], w["temperature"], w["text"]) == (n, t, kind))
each = lambda x, form: " / ".join(format(v, form) for v in x["runs"])
spread = lambda x, form: f'{x["mean"]:{form}} ({min(x["runs"]):{form}} to {max(x["runs"]):{form}})'

def note():
    """Why one length has two rows, in words made from the numbers."""
    a, *rest = [r for r in reads if r["prompt_tokens"] == 128000]; v = a["first_token_s"]["runs"]
    never = [f'{n:,}' for n in dict.fromkeys(r["prompt_tokens"] for r in reads) if max(r["layers_helped"] or 19 for r in reads if r["prompt_tokens"] == n) < 19]
    return (f'A fresh prompt of 128,000 tokens takes about {a["first_token_s"]["mean"]:.0f} s: {len(v)} reads, {min(v):.1f} to {max(v):.1f} s. The second board helps the first to read a long prompt, in chat memory that no chat is\n'
            "using. The server keeps finished chats ready to go on, so beside long ones there is room for fewer of the 19 layers, and the read takes longer"
            + "".join(f': {seconds(r["first_token_s"]["mean"])} with room for {r["layers_helped"]}' for r in rest) + "."
            + (f' Prompts of {" and ".join(never)} tokens were\nmeasured only beside kept chats.' if never else ""))


helped = lambda r: "-" if r["layers_helped"] is None else f'{r["layers_helped"]} of 19'


def card(cell):
    """Watts, core clock and heat of one cell, by stage."""
    say = lambda s: (f'{s["w"]} W, {s["core_mhz"]:,} MHz, ' if s["w"] is not None else "") + (f'{s["max_c"]} C' if s["max_c"] is not None else "-")
    return " | ".join(say(s) for s in cell)


def chart(th):
    top, base = 112, 312
    t = lambda x, y, s, size, fill, a="start", w="normal": (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{a}" font-weight="{w}">{s}</text>')
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="390" viewBox="0 0 880 390" role="img" '
           'aria-label="Seconds to the first token by prompt length, and writing speed">',
           f'<rect width="880" height="390" fill="{th["surface"]}"/>',
           t(24, 34, "DeepSeek-V4.1-Flash-1214 on eight V100s: one request", 18, th["ink"], w="600"),
           t(24, 57, f"Eight V100-SXM2 32 GB, {power}, public text", 13, th["ink2"])]
    for px, pw, title, rows, form, foot in (
            (24, 490, "Seconds to the first token (lower is better)", [(f"{n:,}", v) for n, v in {r["prompt_tokens"]: r["first_token_s"]["mean"] for r in reversed(reads)}.items()][::-1], ".1f", "prompt read cold, tokens; the row with the most help"),
            (566, 290, "Writing, tokens per second (higher is better)", [(f"{n:,}", wrote(n, 0)["tok_s"]["mean"]) for n in CONTEXTS], ".0f", "tokens before the answer; greedy, mean of four kinds of text")):
        hi = max(v for _, v in rows) * 1.12; y = lambda v: base - (base - top) * v / hi
        out += [t(px, top - 18, title, 13, th["ink"], w="600"), f'<line x1="{px}" x2="{px + pw}" y1="{base}" y2="{base}" stroke="{th["grid"]}"/>']
        slot = pw / len(rows)
        for i, (name, v) in enumerate(rows):
            mid, h, w = px + slot * (i + .5), y(v), 24; x, r = mid - w / 2, min(4, (base - y(v)) / 2)
            out += [f'<path d="M{x:.1f},{base} V{h + r:.1f} Q{x:.1f},{h:.1f} {x + r:.1f},{h:.1f} H{x + w - r:.1f} Q{x + w:.1f},{h:.1f} {x + w:.1f},{h + r:.1f} V{base} Z" fill="{th["bar"]}"/>',
                    t(mid, h - 6, format(v, form), 12, th["ink"], "middle"), t(mid, base + 18, name, 11, th["ink2"], "middle")]
        out.append(t(px + pw / 2, base + 38, foot, 11, th["ink2"], "middle"))
    out.append(t(24, 378, f'{d["date"]}. Mean of the runs, lengths rounded. Every number: docs/measurements.md', 10.5, th["ink2"]))
    return "\n".join(out + ["</svg>"]) + "\n"


longest = reads[-1]
clocks = [s["core_mhz"] for s in longest["cards"]]
peak = [max(x) for x in full["peak_mib_by_stage"]]
at_length = {n: [x for x in chats if x["context_each"] == n] for n in sorted({x["context_each"] for x in chats})}
deep = max(at_length)
speed = f"""## Speed

Our own eight cards, {d["date"]}, asked over HTTP, public text. Each figure is the mean of its runs. Lengths are rounded; speeds are computed from the exact ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Seconds to the first token by prompt length, and writing speed" src="docs/img/speed-light.svg" width="880">
</picture>

**Reading a prompt cold**

| Prompt, tokens | Second board helped with | First token | Reading |
|---:|---:|---:|---:|
""" + "\n".join(f'| {r["prompt_tokens"]:,} | {helped(r)} layers | {seconds(r["first_token_s"]["mean"])} | {r["reading_tok_s"]["mean"]:,} tok/s |' for r in reads).replace("- layers", "-") + f"""

{note()}

**A follow-up in a chat of {turns[0]["chat_tokens"]:,} tokens**

| New tokens | First token |
|---:|---:|
""" + "\n".join(f'| {t["new_tokens"]:,} | {seconds(t["first_token_s"]["mean"])} |' for t in turns) + """

**Writing, one chat**, tokens a second

| Tokens before the answer | | Prose | Law | Code | Reasoning |
|---:|---|---:|---:|---:|---:|
""" + "\n".join(f'| {n:,} | {"temperature 1" if t else "greedy"} | ' + " | ".join(f'{wrote(n, t, k)["tok_s"]["mean"]:.0f}' for k in KINDS if k != "all") + " |" for n in CONTEXTS for t in (0, 1)) + f"""

**Several chats at once**, {deep:,} tokens each; they write law, greedy

| Chats | All prompts read after | Writing, each | Writing, in sum |
|---:|---:|---:|---:|
""" + "\n".join(f'| {x["chats"]} | {seconds(x["read"]["last_chat_s"]["mean"])} | {x["write"]["tok_s_each"]["mean"]:.0f} tok/s | {x["write"]["tok_s_in_sum"]["mean"]:.0f} tok/s |' for x in at_length[deep]) + f"""

A request's writing speed depends on its text, because the drafter guesses some text better than other text. Every run, short chats too: [docs/measurements.md](docs/measurements.md).

**Conditions.** {power[0].upper() + power[1:]}, no core clock ceiling. Memory clock {hbm}{stock}. While it read the {longest["prompt_tokens"]:,}-token
prompt the first stage ran at {clocks[0]:,} MHz on average and the second at {clocks[1]:,}, of 1,530.

## Memory

| Card limit @LIMIT@ MiB | First stage | Second stage |
|---|---:|---:|
| Layers | 0 to 19 | 20 to 39, the drafter and the head |
| Fullest card with four chats of {full["prompt_tokens_each"]:,} tokens | {peak[0]:,} MiB | {peak[1]:,} MiB |
| Hottest card in that run | {full["peak_c_by_stage"][0]} C | {full["peak_c_by_stage"][1]} C |

""".replace("@LIMIT@", f'{int(re.search(r"^CARD_LIMIT_MIB=(\d+)$", (ROOT / "config/settings.env.example").read_text(), re.M)[1]):,}')
full_page = f"""# Measurements, {d["date"]}

Every figure is from this build on eight V100-SXM2 32 GB cards: {power}, no core clock ceiling, memory clock {hbm}{stock}. All text is
public: title 28 of the United States Code, and short tasks in prose, law, code and reasoning. The server was asked over HTTP with token ids, so turning text into tokens is not in the times. The settings
are those of [`config/`](../config), in {c["launches"]} launches of the server. The numbers are in [`speed.json`](speed.json), from which `tools/make_pages.py` writes this page, the tables of the front page and the
picture. The figures of the first release are in [measurements-2026-12-21.md](measurements-2026-12-21.md).

"Mean (lowest to highest)" is over the runs of a cell. Lengths are rounded; speeds are computed from the exact ones. The last two columns say how the cards ran during that cell, first stage and second stage: watts and core clock are the mean of the
four cards, the heat is the hottest card's. Cells of under a second and a half have the heat only.

## Reading a prompt cold

| Prompt, tokens | Second board helped with, layers | First token, every run, s | Reading, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---|---|
""" + "\n".join(f'| {r["prompt_tokens"]:,} | {helped(r)} | {each(r["first_token_s"], ".3f")} | {r["reading_tok_s"]["mean"]:,} | {card(r["cards"])} |' for r in reads) + f"""

{note()}

The chat of the follow-ups below, {opening["prompt_tokens"]:,} tokens, was read cold in {each(opening["first_token_s"], ".3f")} s.

## A follow-up in a chat of {turns[0]["chat_tokens"]:,} tokens

The engine has most of the chat already and reads the new tokens and a few before them.

| New tokens | First token, every run, s | First stage | Second stage |
|---:|---:|---|---|
""" + "\n".join(f'| {t["new_tokens"]:,} | {each(t["first_token_s"], ".3f")} | {card(t["cards"])} |' for t in turns) + """

## Writing, one chat

Answers of up to 500 tokens, two prompts of each kind; reasoning is with thinking on. Every output token after the first piece counts. A round is one step of the model, which checks up to five guessed
tokens and adds one. From 61,440 tokens on, the answers of a row block are the turns of one chat, so it grows by some 4,000 tokens on the way.

| Tokens before | Temperature | Text | Tokens a second | A round, ms | Tokens a round | First stage | Second stage |
|---:|---:|---|---:|---:|---:|---|---|
""" + "\n".join(f'| {w["context"]:,} | {w["temperature"]} | {KINDS[w["text"]]} | {spread(w["tok_s"], ".1f")} | {w["ms_a_round"]:.2f} | {w["tokens_a_round"]:.2f} | {card(w["cards"])} |' for w in writing) + """

## Several chats at once

All prompts are sent together and read cold; then all chats write law together, greedy. Two runs.

| Tokens each | Chats | First chat's first token, s | Last chat's first token, s | Reading in sum, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---:|---|---|
""" + "\n".join(f'| {x["context_each"]:,} | {x["chats"]} | {each(x["read"]["first_chat_s"], ".2f")} | {each(x["read"]["last_chat_s"], ".2f")} | {each(x["read"]["tok_s_in_sum"], ",")} | {card(x["read"]["cards"])} |' for x in chats) + f"""

"In sum" adds the chats' own speeds. "Over the whole time" is all their tokens divided by the time from the first chat's first token to the last chat's last.

| Tokens each | Chats | Output, tokens each | Each, tok/s | In sum, tok/s | Over the whole time, tok/s | First stage | Second stage |
|---:|---:|---:|---:|---:|---:|---|---|
""" + "\n".join(f'| {x["context_each"]:,} | {x["chats"]} | {x["write"]["output_tokens_each"]} | {each(x["write"]["tok_s_each"], ".1f")} | {each(x["write"]["tok_s_in_sum"], ".1f")} | {each(x["write"]["tok_s_over_the_whole_time"], ".1f")} | {card(x["write"]["cards"])} |' for x in chats) + f"""

## Four full chats

Four prompts of {full["prompt_tokens_each"]:,} tokens at once with {full["output_tokens_each"]} output tokens each, one launch: all done in {full["all_done_s"]:.1f} s, {full["reading_tok_s"]:,} tok/s in sum. Highest memory of each card, MiB:

| Stage | Card 1 | Card 2 | Card 3 | Card 4 | Hottest |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(f"| {name} | " + " | ".join(f"{v:,}" for v in full["peak_mib_by_stage"][i]) + f' | {full["peak_c_by_stage"][i]} C |' for i, name in enumerate(("First", "Second"))) + "\n"


def swap(text, begin, end, new):
    a = text.index(begin); return text[:a] + new + text[text.index(end, a):]


front = swap((ROOT / "README.md").read_text(), "## Speed\n", "## What it needs\n", speed)
at = next(r for r in reads if r["prompt_tokens"] == 128000)
front, n = re.subn(r"It writes at about \d+ tokens a second[^.]*? and reads a [\d,]+-token prompt in about \d+ seconds\.",
                   f'It writes at about {round(wrote(1024, 0)["tok_s"]["mean"], -1):.0f} tokens a second and reads a {at["prompt_tokens"]:,}-token prompt in about {at["first_token_s"]["mean"]:.0f} seconds.', front)
running, m = re.subn(r"The published speeds were measured at [^.]*\.", f"The published speeds were measured at {power}, with the memory clock at\n{hbm}{stock}.", (ROOT / "RUNNING.md").read_text())
if (n, m) != (1, 1): sys.exit("make_pages.py: README.md or RUNNING.md lost the sentence with the speed or the power")
pages = {"README.md": front, "RUNNING.md": running, "docs/measurements.md": full_page, **{f"docs/img/speed-{name}.svg": chart(th) for name, th in THEMES.items()}}
if "--check" in sys.argv:
    if wrong := [p for p, text in pages.items() if (ROOT / p).read_text() != text]: sys.exit(f"not what docs/speed.json says: {wrong}; run tools/make_pages.py")
else:
    for p, text in pages.items(): (ROOT / p).write_text(text)
