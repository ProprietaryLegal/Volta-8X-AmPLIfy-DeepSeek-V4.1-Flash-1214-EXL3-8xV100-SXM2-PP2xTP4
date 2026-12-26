#!/usr/bin/env python3
"""Build every library of libraries.toml and put it where the engine looks for it. No card is used.

    kernels/build.py --engine engine/src --cuda-12.8 DIR --cuda-12.6 DIR --cuda-12.4 DIR --out DIR --site SITE_PACKAGES --bench DIR [--jobs N] [NAME ...]

Run it with the Python the server runs on: a torch extension only loads into the torch it was built with. scripts/build.sh does all of this.
OUT/<name>/ keeps the library and the compiler's report. A kernel that keeps registers in memory ("spills") stops the build unless the table says
why it is accepted. Beside a library whose loader checks it, its sha256 is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {  # engine files whose text goes into ours: another version would be another kernel
    "gguf_dmv13_x.cuh": "cbe1ae8383c11efd50f3c634bec1993dad8bf8b29288a280fe676fbc641cde0c",
    "mma_fragments_sm70.cuh": "1d895ebb61fe6fb59ebb21b9f67cb276b1279fa1e9884e7ec264bc9a847a66a2",
}
NVCC_FLAGS = ("-std=c++17", "-O3", "-gencode", "arch=compute_70,code=sm_70", "--diag-error=940",
              "-Xcompiler=-Werror=return-type,-fPIC,-fvisibility=default", "-Xptxas=-v", "-lineinfo", "-shared")
TORCH_CUDA_FLAGS = ("-O3", "--diag-error=940", "-Xcompiler=-Werror=return-type", "-Xptxas=-v", "-lineinfo", "-Xcompiler=-fvisibility=hidden")
TORCH_FLAGS = ("-O3", "-Werror=return-type", "-fvisibility=hidden")
CUBLAS = "lib/python3.12/site-packages/nvidia/cublas/lib"


@dataclass(frozen=True)
class Library:
    name: str
    at: str
    to: str
    build: str
    sources: tuple[str, ...]
    prepare: tuple[str, ...]
    include: tuple[str, ...]
    cuda_flags: tuple[str, ...]
    cxx_flags: tuple[str, ...]
    ld_flags: tuple[str, ...]
    define: tuple[str, ...]
    halve: tuple[str, ...]  # kernels whose multiplies lose the machine steps of four unused rows (halve.py)
    cuda: str
    digest: str  # "sidecar": NAME.sha256 beside it; "s4": the json its loader reads; "": its loader asks for none
    spills: str


@dataclass(frozen=True)
class Place:
    engine: Path
    cuda: dict[str, Path]
    out: Path
    site: Path
    bench: Path

    def target(self, lib: Library) -> Path:
        top, _, rest = lib.to.partition("/")
        return self.bench / rest if top == "bench" else self.site / lib.to


def libraries() -> dict[str, Library]:
    def one(name: str, r: dict) -> Library:
        lists = {k: tuple(r.get(k, ())) for k in ("prepare", "include", "cuda_flags", "cxx_flags", "ld_flags", "define", "halve")}
        return Library(name=name, at=r["at"], to=r["to"], build=r["build"], sources=tuple(r["sources"]), cuda=r.get("cuda", "12.8"),
                       digest=r.get("digest", ""), spills=r.get("spills", ""), **lists)
    return {n: one(n, r) for n, r in tomllib.loads((HERE / "libraries.toml").read_text())["library"].items()}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(engine: Path, name: str) -> bytes:
    path = engine / "csrc/sm70_turbomind/ops" / name
    if sha256(path) != PINS[name]:
        raise SystemExit(f"kernels/build.py: {path} is not the version these kernels were written against")
    return path.read_bytes()


def dmv_load(engine: Path, at: Path) -> None:
    """The decode of the packed weights and the multiply, from TurboMind's own file, without its kernels."""
    data = pinned(engine, "gguf_dmv13_x.cuh")
    cut = data.index(b"template <int FMT>\n__device__ __forceinline__ uint32_t x_fold")
    (at / "dmv_load.cuh").write_bytes(data[:cut] + b"}  // namespace\n")


def mma_fragments(engine: Path, at: Path) -> None:
    (at / "mma_fragments_sm70.cuh").write_bytes(pinned(engine, "mma_fragments_sm70.cuh"))


def s4_source(engine: Path, at: Path) -> None:
    """The cuBLAS wrapper's source lies in the engine, whose loader compares it with the library."""
    at.mkdir()
    shutil.copyfile(engine / "vllm/models/deepseek_v41/s4_blas.cpp", at / "s4_blas.cpp")


PREPARE: dict[str, Callable[[Path, Path], None]] = {"dmv_load": dmv_load, "mma_fragments": mma_fragments, "s4_source": s4_source}


def run(command: list[str], log: Path, env: dict[str, str]) -> None:
    with log.open("w") as f:
        f.write(" ".join(command) + "\n")
        f.flush()
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if code:
        raise SystemExit(f"kernels/build.py: {log.parent.name} failed; the end of {log}:\n" + "\n".join(log.read_text().splitlines()[-20:]))


def torch_program(lib: Library, src: Path, out: Path, include: list[str]) -> list[str]:
    """The build in a process of its own: torch prints the compiler's report to file descriptor 1. It is compiled, not loaded: no card is asked for."""
    program = ("import json, sys; from torch.utils import cpp_extension as c; a = json.loads(sys.argv[1]); "
               "c._import_module_from_library = lambda *x: None; import torch; torch.ops.load_library = lambda *x: None; "
               "c.load(name=a['name'], sources=a['sources'], build_directory=a['out'], extra_cflags=a['cxx'], extra_cuda_cflags=a['cuda'], "
               "extra_ldflags=a['ld'], extra_include_paths=a['include'], with_cuda=True, is_python_module=a['module'], verbose=True)")
    return [sys.executable, "-c", program, json.dumps({
        "name": lib.name, "sources": [str(src / s) for s in lib.sources], "out": str(out), "cxx": list(lib.cxx_flags or TORCH_FLAGS),
        "cuda": list(lib.cuda_flags or TORCH_CUDA_FLAGS), "ld": list(lib.ld_flags),
        "include": include, "module": lib.build == "torch-module"})]


def s4_record(library: Path, source: Path) -> str:
    """What the engine asks to know about its cuBLAS wrapper: which file, from which source, against which cuBLAS."""
    import torch
    vendors = [{"relative_path": f"{CUBLAS}/{n}", "sha256": sha256(Path(sys.prefix) / CUBLAS / n)} for n in ("libcublas.so.12", "libcublasLt.so.12")]
    return json.dumps({"schema": "k3.s4.native_artifact.v1", "torch": str(torch.__version__), "cuda": torch.version.cuda, "algorithm": -1,
                       "admitted_rows": [8188], "owner_bytes": 22 * 1024**2, "library_sha256": sha256(library), "cpp_source_sha256": sha256(source),
                       "vendor_libraries": vendors, "cublas_runtime_version": 120804, "cuda_graph_capture": "REFUSED"}, indent=2) + "\n"


def build(lib: Library, place: Place) -> str:
    src, out = place.out / "src" / lib.at, place.out / lib.name
    out.mkdir()
    library, log, cuda = out / f"{lib.name}.so", out / "build.log", place.cuda[lib.cuda]
    env = {**os.environ, "CUDA_HOME": str(cuda), "CUDA_VISIBLE_DEVICES": "", "CXX": "g++-13", "CC": "gcc-13", "TORCH_CUDA_ARCH_LIST": "7.0",
           "MAX_JOBS": "1", "PATH": f"{Path(sys.executable).parent}:{cuda / 'bin'}:{os.environ['PATH']}"}
    include = [i.replace("@engine", str(place.engine)).replace("@site", str(place.site)).replace("@kernels", str(place.out / "src")) for i in lib.include]
    if missing := [i for i in include if not Path(i).is_dir()]:
        raise SystemExit(f"kernels/build.py: {lib.name} needs the headers of {missing[0]}")
    sources, defines = [str(src / s) for s in lib.sources], [f"-D{d}" for d in lib.define]
    match lib.build:
        case "nvcc":
            run([str(cuda / "bin/nvcc"), "-ccbin=g++-13", *(lib.cuda_flags or NVCC_FLAGS), *defines, f"-I{src}", *(f"-I{i}" for i in include), *sources, "-o", str(library)], log, env)
        case "torch" | "torch-module":
            run(torch_program(lib, src, out, include), log, env)
        case "g++":
            run(["g++-13", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread", *defines, "-o", str(library), *sources], log, env)
        case other:
            raise SystemExit(f"kernels/build.py: {lib.name} has the unknown recipe {other!r}")
    if lib.halve:  # cuobjdump comes with 12.8 here and reads every release's libraries
        whole = library.rename(library.with_suffix(".all.so"))
        run([sys.executable, "-B", str(HERE / "halve.py"), str(whole), str(library), *lib.halve], out / "halve.log",
            {**env, "PATH": f"{place.cuda['12.8'] / 'bin'}:{env['PATH']}"})
    spilled = re.findall(r"^.* ([1-9][0-9]*) bytes spill stores.*$", log.read_text(), re.M)
    if spilled and not lib.spills:
        raise SystemExit(f"kernels/build.py: {lib.name} spills {'+'.join(spilled)} bytes, see {log}")
    target = place.target(lib)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(library, target)
    match lib.digest:
        case "sidecar":
            target.with_suffix(".sha256").write_text(sha256(target) + "\n")
        case "s4":
            source = target.with_name("s4_blas.cpp")  # the loader compares it too, and a wheel does not carry it
            shutil.copyfile(src / source.name, source)
            target.with_suffix(".json").write_text(s4_record(target, source))
        case "":
            pass
        case other:
            raise SystemExit(f"kernels/build.py: {lib.name} has the unknown digest rule {other!r}")
    return f"built {lib.name}" + (f" (spills {'+'.join(spilled)} bytes: {lib.spills})" if spilled else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--engine", "--cuda-12.8", "--cuda-12.6", "--cuda-12.4", "--out", "--site", "--bench"):
        p.add_argument(name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("names", nargs="*")
    a = vars(p.parse_args())
    table = libraries()
    if unknown := [n for n in a["names"] if n not in table]:
        raise SystemExit(f"kernels/build.py: no such library: {unknown}")
    place = Place(a["engine"], {r: a[f"cuda_{r}"] for r in ("12.8", "12.6", "12.4")}, a["out"], a["site"], a["bench"])
    for release, home in place.cuda.items():
        said = subprocess.run([str(home / "bin/nvcc"), "--version"], check=True, capture_output=True, text=True).stdout
        if f"release {release}," not in said:
            raise SystemExit(f"kernels/build.py: {home} is not CUDA {release}")
    place.out.mkdir(parents=True)
    shutil.copytree(HERE, place.out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    chosen = [table[n] for n in a["names"] or table]
    for at, step in sorted({(lib.at, step) for lib in chosen for step in lib.prepare}):
        PREPARE[step](place.engine, place.out / "src" / at)
    with ThreadPoolExecutor(a["jobs"]) as pool:
        for line in pool.map(lambda lib: build(lib, place), chosen):
            print(line, flush=True)
    print(f"{len(chosen)} libraries built and installed")


if __name__ == "__main__":
    main()
