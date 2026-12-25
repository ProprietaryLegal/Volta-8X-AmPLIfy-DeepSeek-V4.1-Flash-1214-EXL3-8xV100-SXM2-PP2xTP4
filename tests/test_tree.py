"""CPU checks: the kit's digests, that the pages quote docs/speed.json, and that what the scripts use is what was measured and is all here."""
import hashlib, json, pathlib, re, tomllib, unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
KIT = ROOT / "kit/EXL3-8CARD-over-PP3KIT23"


class Tree(unittest.TestCase):
    def test_manifest(self):
        rows = [l.split("\t") for l in (KIT / "MANIFEST").read_text().splitlines() if l and l[0] != "#"]
        self.assertEqual({r[0] for r in rows}, {str(p.relative_to(KIT / "files")) for p in (KIT / "files").rglob("*") if p.is_file()})
        for path, base, new in rows:
            self.assertEqual(hashlib.sha256((KIT / "files" / path).read_bytes()).hexdigest(), new, path)

    def test_pages_match_data(self):
        d = json.loads((ROOT / "docs/speed.json").read_text())
        front, full = ((ROOT / p).read_text() for p in ("README.md", "docs/measurements.md"))
        for r in d["cold_reads"]:
            self.assertIn(f'| {r["prompt"]} | {r["plain"]["first_token_mean_s"]:.1f} s | {r["final"]["first_token_mean_s"]:.1f} s | '
                          f'{r["final"]["reading_tok_s"]:,} tok/s | {r["final"]["runs"]} |', front)
        for r in d["writing"]:
            self.assertIn(f'| {r["plain"]["mean_tok_s"]} tok/s | {r["final"]["mean_tok_s"]} tok/s |', front)
        f, s = d["follow_up"], d["short_prompt_first_token_s"]
        self.assertIn(f'| {f["plain"]["first_token_mean_s"]:.2f} s | {f["final"]["first_token_mean_s"]:.2f} s |', front)
        self.assertIn(f'| {s["plain"]:.2f} s | {s["final"]:.2f} s |', front)
        for r in d["strict_comparison"]:
            self.assertIn(f'{r["gain_pct"]:.2f} %', full)
            self.assertIn(f'{r["pairs_pct"][0]:.2f}, {r["pairs_pct"][1]:.2f} %', full)
        for mib in d["four_full_slots"]["peak_mib"].values():
            for v in mib:
                self.assertIn(f"{int(v):,}", full)

    def test_switches_are_the_measured_ones(self):
        def read(*files):
            return dict(l.split("=", 1) for f in files for l in f.read_text().splitlines() if l and l[0] != "#")
        served, here = read(KIT / "env/base.env", KIT / "env/final.env"), read(ROOT / "config/engine.env")
        settings, script = read(ROOT / "config/settings.env.example"), (ROOT / "scripts/engine_env.sh").read_text()
        self.assertEqual(settings["CARD_LIMIT_MIB"], served.pop("VLLM_V41_CARD_LIMIT_MIB"))
        self.assertIn("VLLM_PP_LAYER_PARTITION=" + served.pop("VLLM_PP_LAYER_PARTITION") + "\n", script)
        self.assertEqual(here, served)

    def test_kernel_table(self):
        table = tomllib.loads((ROOT / "kernels/libraries.toml").read_text())["library"]
        for name, row in table.items():
            for source in row["sources"]:
                here = ROOT / "kernels" / row["at"] / source
                self.assertTrue(here.is_file() or row["prepare"] == ["s4_source"], f"{name}: {here}")
        for source in (KIT / "csrc").glob("*.cu"):
            self.assertEqual(source.read_bytes(), (ROOT / "kernels/exl3" / source.name).read_bytes(), source.name)
        self.assertIn(f"{len(table)} kernel libraries", (ROOT / "README.md").read_text())

    def test_download_lists(self):
        def rows(name):
            return [l.split() for l in (ROOT / "config" / name).read_text().splitlines() if l[0] != "#"]
        whole = rows("weights.txt")
        self.assertEqual(len({r[3] for r in whole}), len(whole))
        for repository, revision, path, name, size, digest in whole:
            self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", revision) and re.fullmatch(r"[0-9a-f]{64}", digest) and int(size) > 0, name)
        self.assertEqual({r[3] for r in whole if "exl3-L" in r[3]}, {f"model-exl3-L{n:02d}.safetensors" for n in range(40)})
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
