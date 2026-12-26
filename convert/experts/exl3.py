"""An EXL3 decoder of our own in numpy, and DeepSeek's 4-bit values. It shares no code with the encoder, so that one can check the other.

A 16 x 16 tile is a ring of 256 positions, each adding K bits; a position's 16-bit window ends at its own bits; the rule "mul1" turns the window into a
value; the matrix is diag(suh) H W H diag(svh), H the 128 Sylvester matrix over sqrt(128). Written from the description of the format in exllamav3 (MIT).
"""
import json
import struct
from pathlib import Path

import numpy as np

DTYPES = {"I16": "<i2", "F16": "<f2", "I32": "<i4", "I64": "<i8", "I8": "u1", "U8": "u1", "F8_E8M0": "u1", "F32": "<f4"}
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def read(path: Path) -> dict[str, np.ndarray]:
    """A safetensors file, whole."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8 : 8 + n])
    head.pop("__metadata__", None)
    return {k: np.frombuffer(raw[8 + n + v["data_offsets"][0] : 8 + n + v["data_offsets"][1]], DTYPES[v["dtype"]]).reshape(v["shape"]) for k, v in head.items()}


def mul1() -> np.ndarray:
    x = (np.arange(65536, dtype=np.uint64) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    total = sum(((x >> np.uint64(s)) & np.uint64(255)).astype(np.float64) for s in (0, 8, 16, 24))
    step, bias = (float(np.array(v, np.uint16).view(np.float16)) for v in (0x1EEE, 0xC931))
    return ((1024.0 + total) * step + bias).astype(np.float16).astype(np.float32)


def slots() -> np.ndarray:
    """Row-major place in its tile of ring position 8 t + j."""
    t, j = np.divmod(np.arange(256), 8)
    return ((t % 4) * 2 + (j & 1) + np.where(j & 2, 8, 0)) * 16 + t // 4 + np.where(j & 4, 8, 0)


def sylvester() -> np.ndarray:
    h = np.ones((1, 1), np.float64)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


TABLE, SLOTS, H = mul1(), slots(), sylvester()


def windows(tiles: np.ndarray, k: int) -> np.ndarray:
    """[tiles, 16 k] int16 to [tiles, 256] indices into TABLE."""
    p = tiles.astype(np.uint16, copy=False).view(np.uint16).astype(np.uint64)
    words = p[:, 0::2] | (p[:, 1::2] << np.uint64(16))  # 32-bit words, ring bit 0 is the top bit of word 0
    w, off = np.divmod(((np.arange(1, 257) * k) - 16) % (256 * k), 32)
    pair = (words[:, w] << np.uint64(32)) | words[:, (w + 1) % (8 * k)]
    return ((pair >> (np.uint64(48) - off.astype(np.uint64))) & np.uint64(0xFFFF)).astype(np.int64)


def matrix(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """[inputs, outputs]. A trellis of four dimensions is in two halves of the output columns, as w1 and w3 are stored."""
    if trellis.ndim == 4:
        trellis = np.concatenate((trellis[0], trellis[1]), axis=1)
    rows, columns, last = trellis.shape
    if last % 16 or not 2 <= last // 16 <= 5:
        raise ValueError(f"width {last / 16}")
    values = TABLE[windows(trellis.reshape(rows * columns, last), last // 16)]
    tiles = np.empty_like(values)
    tiles[:, SLOTS] = values
    w = tiles.reshape(rows, columns, 16, 16).transpose(0, 2, 1, 3).reshape(rows * 16, columns * 16).astype(np.float64)
    k, n = w.shape
    w = np.matmul(H, w.reshape(k // 128, 128, n)).reshape(k, n)
    w = np.matmul(w.reshape(k, n // 128, 128), H).reshape(k, n)
    return w * suh.astype(np.float64)[:, None] * svh.astype(np.float64)[None, :]


def official(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """DeepSeek's MXFP4: two 4-bit codes a byte, the even column in the low half; a power of two for each 32 columns. [inputs, outputs]."""
    codes = np.empty((weight.shape[0], weight.shape[1] * 2), np.int64)
    codes[:, 0::2], codes[:, 1::2] = weight & 15, weight >> 4
    return (E2M1[codes] * np.repeat(2.0 ** (scale.astype(np.float64) - 127), 32, axis=1)).T
