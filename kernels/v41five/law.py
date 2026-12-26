# SPDX-License-Identifier: Apache-2.0
"""The rule of five.cu keeps the target's law.

    law.py [--texts N] [--rounds N]

1. By enumeration in whole fractions, no rounding at all: vocabulary 3, up to four guesses, 40 random settings. The target's law and the proposal's
   depend on everything before (the proposal's row by row, with words only one of the two can say), whether a guess is looked at depends on the
   guesses before it, and the last word of the vocabulary is the placeholder, behind which nothing is computed. The text of every length is compared
   with the target's law: the difference must be 0.
2. Drawn: many texts, their noise made by the kernel's own functions (request key, the round's start, the word), counted three ways against the
   target's law: the first word of a round, every pair, every word given the two before it.
Every rule that is wrong in one point must be caught by 1 or by 2.
"""

import argparse
import itertools
import math
import random
from fractions import Fraction as F

import numpy as np
import torch

V, DEAD = 3, 2


def random_law(rng, zero=0.2):
    while not sum(w := [0 if rng.random() < zero else rng.randint(1, 9) for _ in range(V)]):
        pass
    return [F(x, sum(w)) for x in w]


def one_setting(rng, guesses, broken):
    """The largest difference between the text's law and the target's, over all texts of guesses + 1 words."""
    history = [h for n in range(guesses + 1) for h in itertools.product(range(V), repeat=n)]
    p, q = {h: random_law(rng) for h in history}, {h: random_law(rng) for h in history}
    stop = {h: rng.random() < 0.25 for h in history}  # after these guesses the next one is not looked at
    said = {}

    def write(text, chance):
        """The rest of the text from the target itself."""
        if not chance:
            return
        if len(text) == guesses + 1:
            said[text] = said.get(text, 0) + chance
            return
        for v in range(V):
            write(text + (v,), chance * p[text][v])

    for x in itertools.product(range(V), repeat=guesses):
        drawn = math.prod(q[x[:i]][x[i]] for i in range(guesses))
        if not drawn:
            continue
        n = odd = 0
        while n < guesses and not (stop[x[:n + 1]] if broken == "peeks_ahead" else stop[x[:n]]) and not odd:
            odd = x[n] == DEAD
            n += 1
        c = [F(1)]
        for i in range(n):
            law = q[x[:i]][x[i]] if broken != "other_q" else (q[x[:i]][x[i]] + F(1, V)) / 2
            c.append(min(F(1), (1 if broken == "no_carry" else c[-1]) * p[x[:i]][x[i]] / law))
        rest = [[max(c[i] * a - b, F(0)) for a, b in zip(p[x[:i]], q[x[:i]])] for i in range(n)]
        h = [F(1)] + [F(1) if c[i] == 1 else sum(rest[i]) / (sum(rest[i]) + 1 - c[i]) for i in range(1, n)] + ([c[n]] if n else [])
        if broken == "first_refusal":  # one after another, with the same chances
            kept = [math.prod(h[1:i + 1]) * (1 - h[i + 1] if i < n else 1) for i in range(n + 1)]
        elif broken == "one_number":  # one uniform number for all of them
            top = [max(h[i + 1:], default=F(0)) for i in range(n + 1)]
            kept = [max(h[i] - top[i], F(0)) for i in range(n + 1)]
        else:
            kept = [h[i] * math.prod(1 - g for g in h[i + 1:]) for i in range(n + 1)]
        for i, chance in enumerate(kept):
            if not chance:
                continue
            if i == n and odd:  # the placeholder is the last word
                write(x[:n], drawn * chance)
                continue
            word = p[x[:i]] if i == n or broken == "no_subtraction" else rest[i]
            total = sum(word)
            if not total:  # c = 1 and p = q: the guess behind is itself a draw from p
                word, total = p[x[:i]], F(1)
            for v in range(V):
                write(x[:i] + (v,), drawn * chance * word[v] / total)
    texts = itertools.product(range(V), repeat=guesses + 1)
    return max(abs(said.get(t, F(0)) - math.prod(p[t[:i]][t[i]] for i in range(guesses + 1))) for t in texts)


BROKEN = ("no_carry", "first_refusal", "no_subtraction", "other_q", "one_number", "peeks_ahead")


def enumerate_all():
    worst = {}
    for broken in (None, *BROKEN):
        rng = random.Random(1223)
        worst[broken] = max(one_setting(rng, 1 + k % 4, broken) for k in range(40))
        print(f"ENUMERATION {broken or 'the rule'}: largest difference {float(worst[broken]):.3g}" + ("" if worst[broken] else " (exactly 0)"), flush=True)
    return worst[None] == 0 and all(worst[b] > F(1, 10**6) for b in BROKEN)


# -- the kernel's noise, on numpy's 64-bit lanes ---------------------------------------------------------------------------------------------------------

M = np.uint64(0xFFFFFFFF)
ACCEPT, LAST = np.uint64(0x5D588B656C078965), np.uint64(0x27BB2EE687B0B0FD)
u64 = np.uint64


def mix(x):
    x = ((x ^ (x >> u64(16))) * u64(0x7FEB352D)) & M
    x = ((x ^ (x >> u64(15))) * u64(0x846CA68B)) & M
    return x ^ (x >> u64(16))


def row_seed(key, place):
    return mix(mix((key & M) ^ mix((key >> u64(32)) ^ u64(0x9E3779B9))) ^ (place & M))


def round_seed(key, start, s):
    return mix((row_seed(key, start) + u64(0x9E3779B9) * u64(s + 1)) & M)


def uniform(seed, word):
    return ((mix(mix(seed ^ word) ^ ((seed + u64(0x6A09E667)) & M)) >> u64(9)).astype(np.float64) + 0.5) / (1 << 23)


def gumbel(seed, words):
    return -np.log(-np.log(uniform(seed[:, None], np.arange(words, dtype=np.uint64)[None])))


def fits(seen, law):
    want = law * seen.sum(-1, keepdims=True)
    keep = want >= 5
    square, free = ((seen - want) ** 2 / np.where(keep, want, 1))[keep].sum(), int(np.maximum(keep.sum(-1) - 1, 0).sum())
    half = lambda x: torch.tensor(x / 2, dtype=torch.float64)  # noqa: E731
    return square, free, float(torch.special.gammaincc(half(free), half(square)))


def draw_rounds(texts, rounds, broken, words=8, guesses=5, seed=5):
    """`texts` requests side by side, `rounds` rounds each: target and proposal know the last word (the proposal also the place in the round)."""
    g = np.random.default_rng(seed)
    a = g.normal(size=(words, words)) * 1.2
    p = np.exp(a) / np.exp(a).sum(1, keepdims=True)
    b = a[None] + g.normal(size=(guesses, words, words)) * 0.9
    q = np.exp(b) / np.exp(b).sum(2, keepdims=True)
    trust = g.normal(size=(guesses, words))  # whether guess s + 1 is looked at: known from the word before it
    key = g.integers(0, 1 << 63, texts, dtype=np.uint64)
    place, last, before = np.ones(texts, np.uint64), np.zeros(texts, int), np.zeros(texts, int)
    first, three, kept_all, looked = np.zeros((words, words)), np.zeros((words, words, words)), 0, 0
    one = np.arange(texts)
    for _ in range(rounds):
        x, lp, lq, prev = np.zeros((texts, guesses), int), np.zeros((texts, guesses + 1, words)), np.zeros((texts, guesses, words)), last
        n, on = np.zeros(texts, int), np.ones(texts, bool)
        for s in range(guesses):
            on = on & (trust[s, prev] > -1.0)
            n += on
            lp[:, s], lq[:, s] = np.log(p[prev]), np.log(q[s, prev])
            noise = row_seed(key, place + u64(s)) if broken == "place_noise" else round_seed(key, place, s)
            x[:, s] = (lq[:, s] + gumbel(noise, words)).argmax(1)
            prev = x[:, s]
        lp[:, guesses] = np.log(p[prev])
        c = np.ones((texts, guesses + 1))
        for i in range(guesses):
            c[:, i + 1] = np.minimum(1, c[:, i] * np.exp(lp[one, i, x[:, i]] - lq[one, i, x[:, i]]))
        rest = np.maximum(c[:, :guesses, None] * np.exp(lp[:, :guesses]) - np.exp(lq), 0)
        total = rest.sum(2)
        tau, open_ = np.zeros(texts, int), np.ones(texts, bool)
        for i in range(guesses, 0, -1):
            chance = np.where(i == n, c[:, i], 1.0)
            if i < guesses:
                chance = np.where(i < n, np.where(c[:, i] == 1, 1.0, total[:, i] / (total[:, i] + 1 - c[:, i] + 1e-300)), chance)
            if broken == "guess_noise":  # the accept number is the guess's own
                u = uniform(round_seed(key, place, i - 1), x[:, i - 1].astype(np.uint64))
            else:
                u = uniform(round_seed(key ^ ACCEPT, place, i), u64(0))
            take = open_ & (i <= n) & (u < chance)
            tau[take], open_ = i, open_ & ~take
        law = np.where((tau == n)[:, None], lp[one, tau], np.log(np.maximum(rest[one, np.minimum(tau, guesses - 1)], 1e-300)))
        word = (law + gumbel(round_seed(key if broken == "last_noise" else key ^ LAST, place, 0), words)).argmax(1)
        for i in range(guesses + 1):
            here = tau >= i
            v = np.where(tau == i, word, x[:, min(i, guesses - 1)])
            np.add.at(three, (before[here], last[here], v[here]), 1)
            if i == 0:
                np.add.at(first, (last, v), 1)
            before, last = np.where(here, last, before), np.where(here, v, last)
        place, kept_all, looked = place + (tau + 1).astype(np.uint64), kept_all + int(tau.sum()) + texts, looked + int(n.sum())
    tests = {"first": fits(first, p), "pairs": fits(three.sum(0), p), "after two": fits(three, p)}
    done = texts * rounds
    print(f"DRAWN {broken or 'the rule'}: {done} rounds, {kept_all} words ({kept_all / done:.3f} a round, {looked / done:.2f} guesses looked at); "
          + "; ".join(f"{k}: chi-square {s:.0f} of {f}, p-value {v:.3g}" for k, (s, f, v) in tests.items()), flush=True)
    return min(v for _, _, v in tests.values())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--texts", type=int, default=5000)
    a.add_argument("--rounds", type=int, default=60)
    o = a.parse_args()
    good = {"enumeration": enumerate_all(), "drawn": draw_rounds(o.texts, o.rounds, None) > 0.001}
    good["caught"] = all(draw_rounds(o.texts, o.rounds, b) < 1e-6 for b in ("place_noise", "guess_noise", "last_noise"))
    print("RESULT", "OK" if all(good.values()) else "FAIL", good)
    raise SystemExit(not all(good.values()))


if __name__ == "__main__":
    main()
