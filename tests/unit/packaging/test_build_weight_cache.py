"""Unit tests for build_weight_cache.py (READY.json schema, check-only, and idempotent skip)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from ultrafast_bench.packaging import build_weight_cache


class BuildWeightCacheTests(unittest.TestCase):
    def _make_fake_wc(self, keys: dict[int, str]):
        fake_weights = types.SimpleNamespace(
            _cache_key=lambda ckpt, rank, world, n_layers: keys[rank],
        )

        def check(runtime, checkpoint, cache, world=4):
            root = Path(cache)
            ready = root / "READY.json"
            sizes = {r["path"]: r["bytes"] for r in json.loads(ready.read_text())["files"]} if ready.is_file() else None
            files = []
            for rank in range(world):
                rel = f"{keys[rank]}/rank{rank}.pt"
                p = root / rel
                if not p.is_file() or p.stat().st_size <= 0:
                    raise ValueError(f"missing {rel}")
                if sizes is not None and sizes.get(rel) != p.stat().st_size:
                    raise ValueError(f"size mismatch {rel}")
                files.append({"rank": rank, "key": keys[rank], "path": rel, "bytes": p.stat().st_size})
            return {"ok": True, "files": files}

        return types.SimpleNamespace(
            load_runtime=lambda rt: (fake_weights, {"torch": "2.9", "flashinfer": "0.6.18"}),
            checkpoint_entries=lambda ckpt: {"config.json": {"size": 2, "mtime": 100}},
            check=check,
        )

    def test_check_only_and_ready_json_refresh_when_all_shards_exist(self):
        keys = {0: "a" * 20, 1: "b" * 20, 2: "c" * 20, 3: "d" * 20}
        fake_wc = self._make_fake_wc(keys)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = root / "runtime"
            ckpt = root / "ckpt"
            out = root / "wcache"
            rt.mkdir()
            ckpt.mkdir()
            (ckpt / "config.json").write_text("{}")
            for r, k in keys.items():
                p = out / k / f"rank{r}.pt"
                p.parent.mkdir(parents=True)
                p.write_bytes(b"x" * (100 + r))

            with patch.object(build_weight_cache, "_import_weight_cache", return_value=fake_wc):
                rc_chk = build_weight_cache.main([
                    "--runtime", str(rt), "--checkpoint", str(ckpt), "--output", str(out), "--check-only",
                ])
                self.assertEqual(rc_chk, 0)

                # When all 4 shards exist, non-check mode refreshes READY.json without needing CUDA
                rc_build = build_weight_cache.main([
                    "--runtime", str(rt), "--checkpoint", str(ckpt), "--output", str(out),
                ])
                self.assertEqual(rc_build, 0)
                ready = json.loads((out / "READY.json").read_text())
                self.assertEqual(ready["version"], 1)
                self.assertEqual(len(ready["files"]), 4)
                self.assertEqual(ready["files"][0]["path"], f"{'a' * 20}/rank0.pt")
                self.assertEqual(ready["files"][0]["bytes"], 100)

    def test_check_only_returns_exit_3_when_shards_missing(self):
        keys = {0: "a" * 20, 1: "b" * 20, 2: "c" * 20, 3: "d" * 20}
        fake_wc = self._make_fake_wc(keys)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = root / "runtime"
            ckpt = root / "ckpt"
            out = root / "wcache"
            rt.mkdir()
            ckpt.mkdir()
            out.mkdir()
            (ckpt / "config.json").write_text("{}")

            with patch.object(build_weight_cache, "_import_weight_cache", return_value=fake_wc):
                rc = build_weight_cache.main([
                    "--runtime", str(rt), "--checkpoint", str(ckpt), "--output", str(out), "--check-only",
                ])
                self.assertEqual(rc, 3)


if __name__ == "__main__":
    unittest.main()
