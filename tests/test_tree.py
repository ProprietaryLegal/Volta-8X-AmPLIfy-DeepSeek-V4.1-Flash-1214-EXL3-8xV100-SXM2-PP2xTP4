"""CPU checks: the kit's digests, that the pages quote docs/speed.json, and that every switch, kernel source and list the scripts use is here."""
import hashlib, json, pathlib, re, subprocess, sys, tomllib, unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
KIT = ROOT / "kit/EXL3-8CARD-over-PP3KIT23"


class Tree(unittest.TestCase):
    def test_manifest(self):
        rows = [l.split("\t") for l in (KIT / "MANIFEST").read_text().splitlines() if l and l[0] != "#"]
        self.assertEqual({r[0] for r in rows}, {str(p.relative_to(KIT / "files")) for p in (KIT / "files").rglob("*") if p.is_file()})
        for path, base, new in rows:
            self.assertEqual(hashlib.sha256((KIT / "files" / path).read_bytes()).hexdigest(), new, path)

    def test_pages_match_data(self):
        subprocess.run([sys.executable, ROOT / "tools/make_pages.py", "--check"], check=True)

    def test_switches(self):
        lines = [l.split("=", 1) for l in (ROOT / "config/engine.env").read_text().splitlines() if l and l[0] != "#"]
        here = dict(lines)
        self.assertEqual(len(here), len(lines), "a switch stands twice")
        self.assertNotIn("VLLM_V41_STORE", here)
        for name, value in here.items():
            self.assertRegex(name, r"^(VLLM|NCCL|OMP|OPENBLAS|TM|CUDA)_[A-Z0-9_]+$")
            self.assertNotIn("/", value, name)  # paths belong to scripts/engine_env.sh
        source = "\n".join(p.read_text() for p in (ROOT / "engine/src/vllm").rglob("*.py"))
        for name in here:
            if name.startswith("VLLM_V41"):
                self.assertIn(f'"{name}"', source, "the engine does not read it")

    def test_kernel_table(self):
        table = tomllib.loads((ROOT / "kernels/libraries.toml").read_text())["library"]
        for name, row in table.items():
            for source in row["sources"]:
                here = ROOT / "kernels" / row["at"] / source.replace("@kernels", str(ROOT / "kernels"))
                self.assertTrue(here.is_file() or row["prepare"] == ["s4_source"], f"{name}: {here}")
        for page in ("README.md", "RUNNING.md"):
            self.assertIn(f"{len(table)} kernel libraries", (ROOT / page).read_text(), page)
        script = (ROOT / "scripts/engine_env.sh").read_text()
        for name, row in table.items():
            if row["to"].startswith("bench/"):
                self.assertIn("$BUILD_DIR/" + row["to"], script, name)

    def test_model_pages(self):
        subprocess.run([sys.executable, ROOT / "tools/make_model_pages.py", "--check"], check=True)

    def test_official_experts(self):
        data = json.loads((ROOT / "config/official-experts.json").read_text())
        self.assertRegex(data["revision"], r"^[0-9a-f]{40}$")
        self.assertLessEqual({int(n) for n in data["layers"]}, set(range(40)))
        for n, row in data["layers"].items():
            self.assertEqual(row["ids"], sorted(set(row["ids"])), n)
            self.assertTrue(row["ids"] and 0 <= row["ids"][0] and row["ids"][-1] < 384, n)
            self.assertEqual([len(d) for d in row["sha256"]], [64] * 4, n)

    def test_download_lists(self):
        def rows(name):
            return [l.split() for l in (ROOT / "config" / name).read_text().splitlines() if l[0] != "#"]
        whole = rows("weights.txt")
        self.assertEqual(len({r[3] for r in whole}), len(whole))
        for repository, revision, path, name, size, digest in whole:
            self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", revision) and re.fullmatch(r"[0-9a-f]{64}", digest) and int(size) > 0, name)
        split = re.search(r"^VLLM_V41_EXL3_SPLIT=(\w+)$", (ROOT / "config/engine.env").read_text(), re.M)  # the stages whose experts lie in four parts: y the first, p the second
        stages = split[1] if split else ""
        experts = {("parts/" if "yp"[n // 20] in stages else "") + f"L{n:02d}-tp{card}.safetensors" for n in range(40) for card in range(4)}
        self.assertEqual({l.split()[1] for l in (ROOT / "config/experts.sha256").read_text().splitlines() if l[0] != "#"}, experts)
        self.assertLessEqual({n if n.startswith("parts/") else "experts/" + n for n in experts}, {r[3] for r in rows("model.txt")})
        files = {}
        for name, size, offset, length, digest in rows("weight-ranges.txt"):
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", digest), name)
            self.assertGreaterEqual(int(offset), files.get(name, 0), name)
            files[name] = int(offset) + int(length)
            self.assertLessEqual(files[name], int(size), name)
        self.assertEqual(set(files), {f"model-{n:05d}-of-00048.safetensors" for n in range(3, 43)})
        self.assertFalse(set(files) & {r[3] for r in whole})


if __name__ == "__main__":
    unittest.main()
