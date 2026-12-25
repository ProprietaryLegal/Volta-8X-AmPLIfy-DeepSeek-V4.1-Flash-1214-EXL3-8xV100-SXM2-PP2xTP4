#!/usr/bin/env python3
"""dense.py CHECKPOINT OUT --template FILE... --ggml LIBGGML_BASE: every weight that is not a routed expert or an Engram table, as one GGUF.

The template (convert/template.py) gives the metadata, the tensor names, shapes and types, and four integer tables of the Engram hash. Every weight
comes from CHECKPOINT (FP8 E4M3 with one power of two per 32 x 32, BF16 and FP32); the Q8_0 and Q5_K ones are made by ggml's own quantizer.
The routed experts are declared, because the loader checks their names, and never loaded from here: they all point at one bank of bytes 0x7E, whose
scales are not numbers, so that a path which did read them could not answer quietly. OUT must have the sha256 in config/converted.sha256.
"""
import argparse
import ctypes
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np
from checkpoint import E4M3, Checkpoint, pinned, sha256

NAME, SOURCE = "DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe"
Q = gguf.GGMLQuantizationType
ALIGN = 32
NAN_BYTE = 0x7E
GLOBALS = {"token_embd.weight": "embed.weight", "output.weight": "head.weight", "output_norm.weight": "norm.weight"}
LAYER = {
    "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight",
    "attn_q_a.weight": "attn.wq_a.weight", "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_q_b.weight": "attn.wq_b.weight", "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight", "attn_output_a.weight": "attn.wo_a.weight",
    "attn_output_b.weight": "attn.wo_b.weight", "attn_sinks.weight": "attn.attn_sink",
    "ffn_gate_inp.weight": "ffn.gate.weight", "exp_probs_b.bias": "ffn.gate.bias",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight", "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "hc_attn_fn.weight": "hc_attn_fn", "hc_attn_base.weight": "hc_attn_base", "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn", "hc_ffn_base.weight": "hc_ffn_base", "hc_ffn_scale.weight": "hc_ffn_scale",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight", "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight", "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight", "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "engram_q.weight": "engram.q_weight", "engram_k.weight": "engram.k_weight", "engram_wkv.weight": "engram.wkv.weight",
}
HASH_TABLES = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")


def is_expert(raw):
    return "_exps.weight" in raw


class Dense(Checkpoint):
    def floats(self, name):
        """The exact FP32 value of a dense tensor (E4M3 x a power of two, BF16 and F32 are all exact in FP32)."""
        raw, dtype, shape = self.raw(name)
        if dtype == "F32":
            out = raw.view("<f4").reshape(shape).astype(np.float32)
        elif dtype == "BF16":
            out = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
        elif dtype == "F8_E4M3":
            scale, stype, sshape = self.raw(name.removesuffix(".weight") + ".scale")
            if stype != "F8_E8M0" or sshape != (shape[0] // 32, shape[1] // 32) or (scale == 255).any():
                raise ValueError(f"{name}: scale {stype} {sshape}")
            if ((raw & 127) == 127).any():
                raise ValueError(f"{name}: NaN code")
            power = np.ldexp(np.float32(1), scale.reshape(sshape).astype(np.int32) - 127)
            out = E4M3[raw].reshape(shape) * np.repeat(np.repeat(power, 32, 0), 32, 1)
        else:
            raise ValueError(f"{name}: dtype {dtype}")
        if not np.isfinite(out).all():
            raise ValueError(f"{name}: nonfinite value")
        return out


class Ggml:
    def __init__(self, path):
        self.fn = ctypes.CDLL(str(path)).ggml_quantize_chunk
        self.fn.restype = ctypes.c_size_t
        self.fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                            ctypes.c_int64, ctypes.c_void_p]

    def quantize(self, values, qtype, threads):
        rows, cols = values.shape
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        if cols % block:
            raise ValueError(f"{cols} columns do not divide into blocks of {block}")
        values = np.ascontiguousarray(values, np.float32)
        out = np.zeros((rows, cols // block * size), np.uint8)
        step = max(1, min(512, rows // threads + 1))

        def one(r):
            n = min(step, rows - r)
            got = self.fn(int(qtype), values[r:].ctypes.data, out[r:].ctypes.data, 0, n, cols, None)
            if got != n * out.shape[1]:
                raise ValueError(f"ggml wrote {got} bytes, not {n * out.shape[1]}")

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(0, rows, step)))
        return out


def source_name(raw):
    if raw in GLOBALS:
        return GLOBALS[raw]
    _, layer, suffix = raw.split(".", 2)
    return f"layers.{layer}.{LAYER[suffix]}"


def as_rows(values):
    return values.reshape(1, -1) if values.ndim == 1 else values


def encode(raw, qtype, values, ggml, threads):
    if qtype == Q.F32:
        return values.astype("<f4").tobytes()
    if qtype == Q.BF16:
        bits = values.view(np.uint32)
        if (bits & 0xFFFF).any():
            raise ValueError(f"{raw}: the checkpoint value is not exact in BF16")
        return (bits >> 16).astype("<u2").tobytes()
    if qtype in (Q.Q5_K, Q.Q8_0):
        return ggml.quantize(as_rows(values), qtype, threads).tobytes()
    raise ValueError(f"{raw}: type {qtype.name} has no writer here")


def template_tensors(paths):
    tensors = {}
    for p in paths:
        for t in gguf.GGUFReader(p).tensors:
            if t.name in tensors:
                raise ValueError(f"template repeats {t.name}")
            tensors[t.name] = t
    return tensors


def copy_metadata(writer, reader, replaced):
    T = gguf.GGUFValueType
    for key, field in reader.fields.items():
        if key.startswith(("GGUF.", "split.", "quantize.imatrix.")) or key in ("general.architecture", *replaced):
            continue
        kind = field.types[0]
        if kind == T.ARRAY:
            writer.add_key_value(key, field.contents(), T.ARRAY, sub_type=field.types[-1])
        else:
            writer.add_key_value(key, field.contents(), kind)
    for key, value in replaced.items():
        writer.add_key_value(key, value, T.STRING)


def build(a):
    out = a.out
    part = out.with_name(out.name + ".part")
    ck, ggml, tensors = Dense(a.checkpoint), Ggml(a.ggml), template_tensors(a.template)
    first = gguf.GGUFReader(a.template[0])
    architecture = first.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(None, architecture)
    copy_metadata(writer, first, {
        "general.name": NAME, "general.basename": NAME, "general.quantized_by": "PLI Labs",
        f"{architecture}.engram.source": SOURCE, f"{architecture}.engram.file": "external"})
    dense = [t for n, t in tensors.items() if not is_expert(n)]
    experts = [t for n, t in tensors.items() if is_expert(n)]
    # Data layout: every dense tensor in template order, then the one expert bank.
    pad = lambda n: (n + ALIGN - 1) // ALIGN * ALIGN
    offset, offsets = 0, {}
    for t in dense:
        offsets[t.name] = offset
        offset += pad(int(t.n_bytes))
    bank = max(int(t.n_bytes) for t in experts)
    for t in experts:
        offsets[t.name] = offset
    kv = b"".join(struct.pack("<Q", len(k.encode())) + k.encode()
                  + writer._pack_val(v.value, v.type, add_vtype=True, sub_type=v.sub_type)
                  for k, v in writer.kv_data[0].items())
    infos = b""
    for t in dense + experts:
        name = t.name.encode()
        shape = [int(x) for x in t.shape]
        infos += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(shape))
        infos += struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", int(t.tensor_type), offsets[t.name])
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(writer.kv_data[0])) + kv + infos
    start = pad(len(head))
    with part.open("wb") as f:
        f.write(head.ljust(start, b"\0"))
        for i, t in enumerate(dense):
            if t.name in HASH_TABLES:
                data = np.ascontiguousarray(t.data).tobytes()
            else:
                values = ck.floats(source_name(t.name))
                if values.size != int(np.prod(t.shape)):
                    raise ValueError(f"{t.name}: {values.shape} against {t.shape}")
                data = encode(t.name, t.tensor_type, values, ggml, a.threads)
            if len(data) != int(t.n_bytes) or f.tell() != start + offsets[t.name]:
                raise ValueError(f"{t.name}: {len(data)} bytes at {f.tell()}")
            f.write(data.ljust(pad(len(data)), b"\0"))
            if i % 100 == 0:
                print(f"{i}/{len(dense)} {t.name}", flush=True)
        left = bank
        while left:
            n = min(left, 64 << 20)
            f.write(bytes([NAN_BYTE]) * n)
            left -= n
        f.flush()
        os.fsync(f.fileno())
    want, got = pinned("converted.sha256")["dense.gguf"], sha256(part)
    if got != want:
        sys.exit(f"dense.py: sha256 {got} is not the {want} of config/converted.sha256; the file is kept as {part}")
    part.rename(out)
    print(f"dense: {len(dense)} tensors, equal to config/converted.sha256")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--template", type=Path, nargs="+", required=True)
    p.add_argument("--ggml", type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    build(p.parse_args())


try:
    main()
except OSError as error:  # a full drive, a missing file, no network
    sys.exit(f"dense.py: {error}; start scripts/convert.sh again")
