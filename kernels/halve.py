#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""halve.py IN.so OUT.so KERNEL ...: takes the steps 1 and 3 of every 8 x 8 multiply out of the machine code (sm_70) of the named kernels of a library built with -DEXL3_TILE_ROWS=4.

A multiply (mma.m8n8k4) is always four machine steps, HMMA.884 STEP0 to STEP3; steps 1 and 3 make its rows 2, 3, 6 and 7. A tile of four rows has nothing there: nobody reads these sums, but PTX has no
multiply without them and ptxas leaves them in. Here they go, and everything else stays: the same instructions in the same order, each warp at the same moments as before, for the cycles a step was given go to the
instruction before it. What a step frees is for the other warps of its quarter.

What is changed, and nothing more: the bytes of .text.KERNEL (the instructions behind a step move up, the end is filled with NOP), the targets of its branches, its jump table in .nv.constant2, and the places of
instructions named in .nv.info. The library keeps its size. Before it writes, halve.py proves on the instructions (cuobjdump's text) that
  - each multiply is STEP0, 1, 2, 3 on the same inputs, in one stretch without a branch or a target in it;
  - no instruction that stays can read what a step that goes has written (every path, from the program's own branches);
  - a step that stays can tell what the one behind it told (the marks others wait for), and nobody waits for a mark sooner than two cycles after it is set;
and after it has written, that cuobjdump reads the new library as the old one without the steps, with every branch at the same instruction as before. Anything it does not know stops it.
"""

from __future__ import annotations

import re
import struct
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import takewhile
from pathlib import Path

SIZE, NOWHERE, CONTROL = 16, 7, 105
NOP = 0x000FC00000000000_0000000000007918
# Operations that take 32 bits from every register they name (with these modifiers they take 64 from some).
NARROW = {"IMAD", "IDP", "IADD3", "LOP3", "PRMT", "SHF", "LEA", "SEL", "MOV", "ISETP", "FSETP", "FADD", "FMUL", "FFMA", "HADD2", "HMUL2", "HFMA2", "IMNMX"}
WIDER = re.compile(r"^(?!LEA|SHF).*\.(WIDE|HI|64)")  # LEA.HI and SHF.HI name both halves of a 64-bit value apart
COPIES = ("IMAD.MOV.U32", "MOV")  # 32 bits from one register to another
# Attributes of .nv.info.KERNEL (names: cuobjdump -elf). Which of an attribute's words are places of instructions: all (EXIT, S2RCTAID, COOP_GROUP, INT_WARP_WIDE), every second one (UNUSED_LOAD_BYTE: a
# place and a mask), the first and all from the fourth on (INDIRECT_BRANCH_TARGETS: the branch, 0, how many, its targets).
PLACES = {
    0x1C: lambda n: range(n), 0x1D: lambda n: range(n), 0x28: lambda n: range(n), 0x31: lambda n: range(n), 0x44: lambda n: range(0, n, 2),
    0x34: lambda n: (0, *range(3, n)),
}  # fmt: skip
# CTAIDZ_USED, MAX_THREADS, PARAM_CBANK, KPARAM_INFO, CBANK_PARAM_SIZE, MAXREG_COUNT, CRS_STACK_SIZE, COOP_GROUP_MASK_REGIDS, SW_WAR, CUDA_API_VERSION: no places.
PLAIN = {0x04, 0x05, 0x0A, 0x17, 0x19, 0x1B, 0x1E, 0x29, 0x36, 0x37}


@dataclass(frozen=True, slots=True)
class Control:
    """Bits 105 to 125 of an instruction: cycles to the warp's next one, a hint, the marks set when it has written and has read, the marks it waits for, the inputs kept for the next one."""

    stall: int
    hint: int
    write: int
    read: int
    wait: int
    reuse: int

    @classmethod
    def of(cls, word: int) -> Control:
        c = word >> CONTROL
        return cls(c & 15, c >> 4 & 1, c >> 5 & 7, c >> 8 & 7, c >> 11 & 63, c >> 17 & 15)

    def into(self, word: int) -> int:
        if not (1 <= self.stall <= 15):
            raise SystemExit(f"a stall of {self.stall} cycles does not fit")
        c = self.stall | self.hint << 4 | self.write << 5 | self.read << 8 | self.wait << 11 | self.reuse << 17
        return word & ~(((1 << 21) - 1) << CONTROL) | c << CONTROL


@dataclass(frozen=True, slots=True)
class Instruction:
    at: int
    word: int
    text: str

    @property
    def op(self) -> str:
        return re.sub(r"^@!?\w+ ", "", self.text).split()[0]

    @property
    def always(self) -> bool:
        return not self.text.startswith("@")


def listing(lib: Path) -> dict[str, list[Instruction]]:
    text = subprocess.run(["cuobjdump", "-sass", "-arch", "sm_70", str(lib)], check=True, capture_output=True, text=True).stdout
    parts = re.split(r"Function : (\S+)", text)
    out = {}
    for name, body in zip(parts[1::2], parts[2::2]):
        found = re.findall(r"/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*;?\s+/\* 0x([0-9a-f]{16}) \*/\s*\n\s*/\* 0x([0-9a-f]{16}) \*/", body)
        out[name] = [Instruction(int(at, 16), int(high, 16) << 64 | int(low, 16), t) for at, t, low, high in found]
        if [i.at for i in out[name]] != list(range(0, SIZE * len(out[name]), SIZE)):
            raise SystemExit(f"{name}: cuobjdump's text has gaps")
    return out


# ---- what an instruction reads and writes: too much rather than too little for reads, never too much for writes
def registers(text: str, i: Instruction) -> tuple[set[int], set[int]]:
    """(may read, surely writes) of the vector registers."""
    body = re.sub(r"^@!?\w+ ", "", i.text)
    op, _, rest = body.partition(" ")
    names = [p.strip() for p in rest.split(",")]
    number = lambda s: [int(n) for n in re.findall(r"(?<![A-Z])R(\d+)", s)]  # noqa: E731
    wide = 4 if ".128" in op else 2 if ".64" in op or op.startswith(("HMMA", "CS2R", "IMAD.WIDE")) else 1
    no_result = op.startswith(("ST", "EXIT", "BRA", "BRX", "NOP", "BPT", "ISETP", "FSETP", "PSETP", "PLOP3", "ATOM"))
    narrow = op.split(".")[0] in NARROW and not WIDER.search(op)
    factors = (1, 2) if op.startswith("IMAD.WIDE") and len(names) == 4 else ()  # two of 32 bits, only what is added to their product takes two registers
    writes, reads = set(), set()
    first = 1 if names and names[0] == "PT" and op.startswith("SHFL") else 0
    for k, name in enumerate(names):
        for r in number(name):
            if k == first and not no_result:
                if i.always:
                    writes |= set(range(r, r + (2 if op.startswith("CS2R") and ".32" not in op else wide)))
            else:
                # an address or a value may take two registers (one of shared memory takes one), what is stored as many as the instruction says
                reads |= set(range(r, r + (wide if op.startswith("ST") and k else 1 if narrow or k in factors or op.startswith("LDS") else 2)))
    return reads, writes


def written(i: Instruction) -> list[int]:
    """The one register a copy writes, under a condition too."""
    return [int(n) for n in re.findall(r"^(?:@!?\w+ )?\S+ R(\d+),", i.text)]


def target(i: Instruction) -> int | None:
    """Of a branch; of BSSY the place where the lanes that part behind it meet again."""
    m = re.search(r"\b(?:BRA(?:\.\w+)*|BSSY B\d+,) 0x([0-9a-f]+)", i.text)
    return int(m.group(1), 16) if m else None


def displacement(word: int) -> int:
    """Bytes from the next instruction, as BRA and BRX hold them: 48 bits from bit 32 on, with a sign."""
    d = word >> 32 & (1 << 48) - 1
    return d - (1 << 48) if d >> 47 else d


def with_displacement(word: int, d: int) -> int:
    return word & ~(((1 << 48) - 1) << 32) | (d & (1 << 48) - 1) << 32


def flow(code: list[Instruction], table: list[int]) -> list[list[int]]:
    """Where each instruction may go on, as places in the list."""
    out = []
    meet: dict[str, list[int]] = {}  # of each barrier register: where BSYNC may go on
    for i in code:
        if i.op == "BSSY":
            meet.setdefault(i.text.split()[1].rstrip(","), []).append(target(i) // SIZE)
    for k, i in enumerate(code):
        nexts = [] if i.always and i.op in ("EXIT", "BRX", "BPT.TRAP") or i.always and i.op == "BRA" else [k + 1]
        if i.op == "BRA":
            nexts.append(target(i) // SIZE)
        elif i.op == "BRX":
            nexts += [t // SIZE for t in table]
        elif i.op == "BSYNC":
            nexts += meet[i.text.split()[-1]]
        elif i.op not in ("BSSY", "WARPSYNC") and not re.fullmatch(r"BMOV\.32\.CLEAR RZ, B\d+", i.text) and re.match(r"(CALL|RET|BSSY|BSYNC|BREAK|JMP|JMX|KILL|WARPSYNC|YIELD|LEPC|RPCMOV|BMOV)", i.op):
            raise SystemExit(f"{i.op} at {i.at:#x}: not known here")
        out.append([n for n in nexts if n < len(code)])
    return out


def steps(code: list[Instruction], border: set[int]) -> dict[int, int]:
    """STEP1 and STEP3 of every multiply -> the step before it, which stays."""
    gone, open_ = {}, []
    for k, i in enumerate(code):
        if k in border and open_:
            raise SystemExit(f"a branch or its target inside a multiply at {i.at:#x}")
        if "HMMA" not in i.op:
            continue
        m = re.fullmatch(r"HMMA\.884\.F32\.F32\.STEP([0-3]) (R\d+), (R\d+)(?:\.reuse)?\.ROW, (R\d+)(?:\.reuse)?\.COL, (R\d+|RZ)", i.text)
        if not m or int(m.group(1)) != len(open_) or open_ and open_[0][1] != m.group(3, 4):
            raise SystemExit(f"not a multiply of four steps on the same inputs at {i.at:#x}: {i.text}")
        open_.append((k, m.group(3, 4)))
        if len(open_) == 4:
            gone[open_[1][0]], gone[open_[3][0]] = open_[0][0], open_[2][0]
            open_ = []
    if open_ or not gone:
        raise SystemExit("no multiply, or half of one")
    return gone


def unread(code: list[Instruction], nexts: list[list[int]], gone: dict[int, int]) -> None:
    """No instruction that stays may read a register that a step that goes wrote last, or a copy of it, but to copy it."""
    before: list[set[int]] = [set() for _ in code]
    work = [0]
    seen = {0}
    while work:
        k = work.pop()
        reads, writes = registers(code[k].text, code[k])
        dirty = before[k]
        if k in gone:
            r = int(re.search(r" R(\d+),", code[k].text).group(1))
            after = dirty | {r, r + 1}
        else:
            if "HMMA" in code[k].op:
                a, b, c = (int(x) if x != "RZ" else None for x in re.findall(r"(?:R(?=\d)|(?=RZ))(\d+|RZ)", code[k].text.split(",", 1)[1])[:3])
                reads = {x + d for x in (a, b, c) if x is not None for d in (0, 1)}
            copies = code[k].op in COPIES
            if (hit := reads & dirty) and not copies:
                raise SystemExit(f"{code[k].text} at {code[k].at:#x} may read R{min(hit)}, which a step that goes has written")
            # A copy hands the unread value on: the compiler moves all eight sums of a multiply from one loop's registers to another's.
            after = dirty | set(written(code[k])) if copies and hit else dirty - writes
        for n in nexts[k]:
            if n not in seen or not after <= before[n]:
                before[n] |= after
                seen.add(n)
                work.append(n)


def with_marks(stays: Control, goes: Control, between: list[Control], at: int) -> Control:
    """The step that stays tells too what the one after it told: who waits for these marks waits for the same inputs, and for the sums that are left."""
    if stays.read == goes.write != NOWHERE:
        # One mark told that the first step has read and then that the second has written. Written comes after read, so it now tells the one thing.
        stays = replace(stays, write=stays.read if stays.write == NOWHERE else stays.write, read=NOWHERE)
        between = []
    for a, b in ((stays.write, goes.write), (stays.read, goes.read)):
        if a != b and NOWHERE not in (a, b) or a != b != NOWHERE and any(c.wait >> b & 1 for c in between):
            raise SystemExit(f"the step at {at:#x} sets the mark {b}, which the one before it cannot set in its place")
    return replace(stays, write=min(stays.write, goes.write), read=min(stays.read, goes.read))  # NOWHERE is the largest


def halve(code: list[Instruction], table: list[int]) -> tuple[list[int], dict[int, int]]:
    """The new words, and old place -> new place for every instruction (a step that goes: the next one that stays)."""
    nexts = flow(code, table)
    border = {t for k, n in enumerate(nexts) for t in n if t != k + 1} | {target(i) // SIZE for i in code if i.op == "BSSY"} | {k + 1 for k, i in enumerate(code) if i.op in ("BRA", "BRX", "EXIT", "BSYNC")}
    gone = steps(code, border)
    unread(code, nexts, gone)
    kept, control = [], {}
    owed = 0  # marks a step that goes waited for: the next instruction waits instead
    for k, i in enumerate(code):
        c = Control.of(i.word)
        if k in gone:
            if not i.always or not kept:
                raise SystemExit(f"{i.text}: a step under a condition, or the first instruction")
            stays = gone[k]
            control[stays] = with_marks(control[stays], c, [Control.of(code[j].word) for j in range(stays + 1, k)], i.at)
            if "STEP3" in i.text:  # behind STEP1 comes STEP2 with the same inputs, behind STEP3 come others
                control[stays] = replace(control[stays], reuse=c.reuse)
            last = kept[-1]
            control[last] = replace(control[last], stall=control[last].stall + c.stall)
            owed |= c.wait
            continue
        control[k] = replace(c, wait=c.wait | owed)
        owed = 0
        kept.append(k)
    # A mark is seen two cycles after the instruction that sets it.
    for a, b in zip(kept, kept[1:]):
        marks = {control[a].write, control[a].read} - {NOWHERE}
        if any(control[b].wait >> m & 1 for m in marks) and control[a].stall < 2:
            control[a] = replace(control[a], stall=2)
    new = {k: n for n, k in enumerate(kept)}
    place, following = {}, len(kept)
    for k in reversed(range(len(code))):
        following = new.get(k, following)
        place[k * SIZE] = following * SIZE
    words = []
    for k in kept:
        i, at = code[k], new[k] * SIZE
        word = control[k].into(i.word) if k in control and control[k] != Control.of(i.word) else i.word
        if i.op in ("BRA", "BSSY"):
            if displacement(i.word) != target(i) - i.at - SIZE:
                raise SystemExit(f"{i.text} at {i.at:#x}: its bits say {displacement(i.word):#x}")
            word = with_displacement(word, place[target(i)] - at - SIZE)
        elif i.op == "BRX":
            if displacement(i.word) != -i.at - SIZE:
                raise SystemExit(f"{i.text} at {i.at:#x}: its bits say {displacement(i.word):#x}")
            word = with_displacement(word, -at - SIZE)
        words.append(word)
    return words + [NOP] * (len(code) - len(words)), place


# ---- the library
@dataclass(frozen=True, slots=True)
class Section:
    name: str
    at: int  # in the file
    size: int


def sections(data: bytes) -> list[Section]:
    """Of the device ELF that has programs."""
    out, start = [], -1
    while (start := data.find(b"\x7fELF", start + 1)) >= 0:
        if struct.unpack_from("<H", data, start + 18)[0] != 190:
            continue
        (offset,), (each, count, names) = struct.unpack_from("<Q", data, start + 40), struct.unpack_from("<3H", data, start + 58)
        heads = [struct.unpack_from("<IIQQQQ", data, start + offset + k * each) for k in range(count)]
        for name, _, _, _, at, size in heads:
            s = start + heads[names][4] + name
            out.append(Section(data[s : data.index(b"\0", s)].decode(), start + at, size))
    return out


def attributes(data: bytes, where: Section) -> Iterator[tuple[int, int, int]]:
    """Of a section .nv.info.KERNEL: attribute, where its words begin, how many they are."""
    at, end = where.at, where.at + where.size
    while at < end:
        form, attribute, size = struct.unpack_from("<BBH", data, at)
        if form not in (1, 2, 3, 4):
            raise SystemExit(f"{where.name}: a form {form}")
        length = size if form == 4 else 0
        if attribute not in PLACES and attribute not in PLAIN:
            raise SystemExit(f"{where.name}: attribute {attribute:#x} is not known here, {length} bytes")
        yield attribute, at + 4, length // 4
        at += 4 + length


def info(data: bytearray, where: Section, place: dict[int, int]) -> None:
    for attribute, at, words in attributes(bytes(data), where):
        for k in PLACES[attribute](words) if attribute in PLACES else ():
            struct.pack_into("<I", data, at + 4 * k, place[struct.unpack_from("<I", data, at + 4 * k)[0]])


def jumps(data: bytes, code: list[Instruction], table: Section | None, where: Section) -> list[int]:
    """The entries of the jump table: the first words of constant bank 2, those that .nv.info names as the targets of the one BRX."""
    branches = [i.at for i in code if i.op == "BRX"]
    named = [struct.unpack_from(f"<{n}I", data, at) for attribute, at, n in attributes(data, where) if attribute == 0x34]
    if not branches and not named:
        return []
    if table is None or len(branches) != 1 or len(named) != 1 or named[0][:3] != (branches[0], 0, len(named[0]) - 3):
        raise SystemExit("not one BRX with one table")
    entries = list(takewhile(lambda w: w in named[0][3:], struct.unpack_from(f"<{table.size // 4}I", data, table.at)))
    if set(entries) != set(named[0][3:]):
        raise SystemExit("the jump table does not hold what .nv.info names")
    return entries


def main(source: Path, to: Path, kernels: list[str]) -> None:
    data, programs = bytearray(source.read_bytes()), listing(source)
    found = {s.name: s for s in sections(bytes(data))}
    moved: dict[str, dict[int, int]] = {}
    for kernel in kernels:
        names = [n for n in programs if re.search(rf"\d{kernel}(?=[EIN])", n)]
        if len(names) != 1:
            raise SystemExit(f"{kernel}: {len(names)} programs of that name")
        name, code = names[0], programs[names[0]]
        text, table = found[f".text.{name}"], found.get(f".nv.constant2.{name}")
        if text.size != len(code) * SIZE or [int.from_bytes(data[text.at + i.at : text.at + i.at + SIZE], "little") for i in code] != [i.word for i in code]:
            raise SystemExit(f"{kernel}: the file and cuobjdump differ")
        entries = jumps(bytes(data), code, table, found[f".nv.info.{name}"])
        words, place = halve(code, entries)
        moved[name] = place
        data[text.at : text.at + text.size] = b"".join(w.to_bytes(SIZE, "little") for w in words)
        for k, e in enumerate(entries):
            struct.pack_into("<I", data, table.at + 4 * k, place[e])
        info(data, found[f".nv.info.{name}"], place)
    to.write_bytes(data)
    # Read back: the old text without the steps, every branch at the instruction it had.
    again = listing(to)
    for name, code in programs.items():
        new = again[name]
        if name not in moved:
            if new != code:
                raise SystemExit(f"{name} changed")
            continue
        place = moved[name]
        want = [i for k, i in enumerate(code) if "STEP1" not in i.text and "STEP3" not in i.text]
        plain = lambda t: re.sub(r"\.reuse", "", t)  # noqa: E731
        for old, now in zip(want, new):
            t = old.text
            if (b := target(old)) is not None:
                t = t.replace(f"{b:#x}", f"{place[b]:#x}")
            elif old.op == "BRX":
                t = re.sub(r"-0x[0-9a-f]+", f"-{now.at + SIZE:#x}", t)
            if plain(t) != plain(now.text):
                raise SystemExit(f"read back {now.text} at {now.at:#x} where {t} was meant")
        if any(i.text != "NOP" for i in new[len(want) :]):
            raise SystemExit("the end is not empty")
        steps_gone = len(code) - len(want)
        print(f"{name}: {steps_gone} of {sum('HMMA' in i.op for i in code)} steps of the multiplies are out, {len(want)} of {len(code)} instructions left")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
