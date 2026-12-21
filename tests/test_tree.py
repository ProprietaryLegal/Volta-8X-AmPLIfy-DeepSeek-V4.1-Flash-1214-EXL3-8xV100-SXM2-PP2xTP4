"""CPU checks: the kit's digests, and that the pages quote docs/speed.json."""
import hashlib, json, pathlib, unittest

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


if __name__ == "__main__":
    unittest.main()
