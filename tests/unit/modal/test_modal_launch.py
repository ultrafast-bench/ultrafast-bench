"""CPU-only regression checks for budget, cleanup, and smoke acceptance gates."""
import asyncio
from contextlib import asynccontextmanager, nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from ultrafast_bench.modal import config
from ultrafast_bench.modal import inputs as modal_inputs
from ultrafast_bench.modal import launch as modal_launch
from ultrafast_bench.modal import smoke as modal_smoke


class Gates(unittest.TestCase):
    def test_gpu_admission_requires_cold_resource_bounded_matching_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cloud = root / "cloud"
            (cloud / "artifacts").mkdir(parents=True)
            args = NS(local_report=root / "smoke.json", cpu_report=cloud / "run.json", image="pinned")
            common = dict(passed=True, image="pinned", manifest_sha256="manifest",
                          helpers=modal_launch.helper_hashes(), jit_preparation=False,
                          jit_preflight={"no_rebuild": True})
            local = dict(common, prepared_only=False, elapsed_seconds=100,
                         initial_resources={"memory.max": str(config.MEMORY_LIMIT_MIB * 2**20)},
                         cpu_topology={"physical_cores": config.CPU_LIMIT})
            cpu = dict(common, prepared_only=True)
            run = dict(passed=True, cleanup_verified=True, mode="cpu-smoke")
            cold = dict(method="private-reflink-inodes", cold_page_cache=True)
            inputs = dict(verification={"weights_read_seconds": 300})
            fixtures = [(args.local_report, local), (cloud / "artifacts/smoke.json", cpu),
                        (args.cpu_report, run), (root / "local-inputs.json", cold),
                        (cloud / "artifacts/inputs.json", inputs)]

            def save():
                for path, value in fixtures:
                    path.write_text(json.dumps(value))

            save()
            self.assertEqual(modal_launch.preflight_gpu(args, "manifest")["projected_seconds"], 400)
            for target, key, value, message in [
                (local, "image", "different", "Stale"),
                (local, "jit_preparation", True, "Stale"),
                (local["initial_resources"], "memory.max", "max", "memory limit"),
                (local["cpu_topology"], "physical_cores", 64, "CPU count"),
                (cold, "cold_page_cache", False, "cold input"),
                (run, "cleanup_verified", False, "cleanup"),
                (inputs["verification"], "weights_read_seconds", 1000, "work window"),
            ]:
                previous = target[key]
                target[key] = value
                save()
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                    modal_launch.preflight_gpu(args, "manifest")
                target[key] = previous

    def test_jit_path_and_dirty_cache_are_rejected_before_gpu_work(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inputs, cache = root / "inputs", root / "cache"
            inputs.mkdir()
            cache.mkdir()
            ninja = cache / "build.ninja"
            ninja.write_text("# synthetic build specification\n")
            metadata = root / "cache.json"
            value = dict(input_realpath="/different/volume", builds={"build.ninja": modal_inputs.digest(ninja)})
            metadata.write_text(json.dumps(value))
            with patch.object(modal_smoke.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "JIT input path differs"):
                    modal_smoke.jit_preflight(inputs, cache, metadata)
                run.assert_not_called()
                value["input_realpath"] = str(inputs.resolve())
                metadata.write_text(json.dumps(value))
                run.return_value = NS(stdout="[1/1] nvcc large_module.cu\n")
                with self.assertRaisesRegex(RuntimeError, "would rebuild"):
                    modal_smoke.jit_preflight(inputs, cache, metadata)
                run.return_value = NS(stdout="ninja: no work to do.\n")
                self.assertTrue(modal_smoke.jit_preflight(inputs, cache, metadata)["no_rebuild"])
                ninja.write_text("# changed compiler command\n")
                with self.assertRaisesRegex(RuntimeError, "specification changed"):
                    modal_smoke.jit_preflight(inputs, cache, metadata)

    def test_long_runtime_compilation_stops_but_finished_compilers_are_forgotten(self):
        with tempfile.TemporaryDirectory() as d:
            comm = Path(d) / "123" / "comm"
            comm.parent.mkdir()
            comm.write_text("nvcc\n")
            seen = {}
            with patch.object(modal_smoke.Path, "glob", return_value=[comm]), \
                    patch.object(modal_smoke.time, "monotonic", side_effect=[0, 1, config.MAX_RUNTIME_COMPILE_SECONDS + 1]):
                modal_smoke.reject_runtime_compilation(seen)
                modal_smoke.reject_runtime_compilation(seen)
                with self.assertRaisesRegex(RuntimeError, "Runtime compiler nvcc exceeded"):
                    modal_smoke.reject_runtime_compilation(seen)
            comm.unlink()
            with patch.object(modal_smoke.Path, "glob", return_value=[comm]):
                modal_smoke.reject_runtime_compilation(seen)
            self.assertEqual(seen, {})

    def test_rank0_only_detailed_logging_does_not_hide_completed_ranks(self):
        log = "[rank0 12:00:00] [rank0] all weights loaded in 30s from cache /cache/rank0.pt\n"
        for rank in range(4):
            log += f"[rank{rank} 12:00:00] weights 30s\n"
        self.assertEqual(modal_smoke.cache_load_evidence(log)["ranks"], 4)
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            modal_smoke.cache_load_evidence(log.replace("[rank3 12:00:00] weights 30s\n", ""))
        with self.assertRaisesRegex(RuntimeError, "rank 0"):
            modal_smoke.cache_load_evidence(log + "[rank0 12:00:01] weights 31s\n")

    def test_input_mount_must_be_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "writable"):
                modal_inputs.prepare(NS(root=d))
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_bad_manifest_is_rejected_before_runtime_import(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "manifest.json").write_text("{}")
            with patch.object(modal_inputs, "runtime_identity") as runtime:
                with self.assertRaisesRegex(RuntimeError, "Manifest digest"):
                    modal_inputs.read_manifest(d, "0" * 64, "unused")
                runtime.assert_not_called()

    def test_output_tokens_and_timings_are_checked_on_every_rank(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            records = [dict(kind="time", context=1242, variant=v, n_nodes=1437,
                            samples=[dict(ms=1, ms_per_round=1, rounds=1, tokens=[12, 34])])
                       for v in ["base", "cand", "cand", "base"]]
            for rank in range(4):
                (out / f"iter1.rank{rank}.json").write_text(json.dumps(records))
            for suffix in ["json", "md", "manifest.json"]:
                (out / f"iter1.{suffix}").write_text("{}")
            (out / "abd/outbox").mkdir(parents=True)
            (out / "abd/outbox/job.json").write_text('{"error":null}')
            self.assertEqual(modal_smoke.verify_result(out, 12, 100)["jobs"], 1)
            # A different free-running visit remains visible in the report;
            # disagreement between TP ranks in the same visit still fails.
            records[2]["samples"][0]["tokens"] = [12, 56]
            for rank in range(4):
                (out / f"iter1.rank{rank}.json").write_text(json.dumps(records))
            self.assertFalse(modal_smoke.verify_result(out, 12, 100)["tokens_equal_across_visits"])
            records[1]["samples"][0]["tokens"] = [12, 99]
            (out / "iter1.rank3.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(RuntimeError, "output differs"):
                    modal_smoke.verify_result(out, 12, 100)
            records[1]["samples"][0]["tokens"] = [12, 34]
            records[1]["samples"][0]["ms_per_round"] = float("nan")
            (out / "iter1.rank3.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(RuntimeError, "timing"):
                    modal_smoke.verify_result(out, 12, 100)


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_budget_rejects_before_any_remote_creation(self):
        with tempfile.TemporaryDirectory() as d:
            args = NS(mode="gpu-smoke", state=Path(d))
            ledger = dict(runs=[dict(reserved_or_upper_usd=10.0)])
            with self.assertRaisesRegex(RuntimeError, "Insufficient budget"):
                await modal_launch.execute(args, "0" * 64, ledger, Path(d) / "ledger.json", {})

    async def test_failures_and_cancellation_terminate_without_retry(self):
        for failure in [RuntimeError("synthetic wait failure"), asyncio.CancelledError()]:
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as d:
                @asynccontextmanager
                async def running(**kwargs):
                    yield

                async def lines():
                    yield "synthetic log\n"

                sandbox = NS(object_id="sb-synthetic", stdout=lines(), stderr=lines(),
                             wait=NS(aio=AsyncMock(side_effect=failure)),
                             poll=NS(aio=AsyncMock(return_value=17)),
                             terminate=NS(aio=AsyncMock()))
                app = NS(app_id="ap-synthetic", run=NS(aio=running))
                volume = NS(hydrate=NS(aio=AsyncMock()))
                create = AsyncMock(return_value=sandbox)
                fake = NS(Volume=NS(from_name=lambda *a, **k: volume), App=lambda *a: app,
                          Image=NS(from_registry=lambda *a, **k: None),
                          Secret=NS(from_name=lambda *a, **k: None),
                          Sandbox=NS(create=NS(aio=create)), enable_output=nullcontext)
                volume.with_mount_options = lambda **k: volume
                args = NS(mode="cpu-smoke", state=Path(d), image="pinned", volume="inputs", output_volume="outputs")
                ledger = dict(runs=[])
                with patch.dict("sys.modules", {"modal": fake}), \
                        patch.object(modal_launch, "collect", new=AsyncMock()), \
                        patch.object(modal_launch, "billing_snapshot", return_value={}):
                    with self.assertRaises(type(failure)):
                        await modal_launch.execute(args, "0" * 64, ledger, Path(d) / "ledger.json", {})
                create.assert_awaited_once()
                sandbox.terminate.aio.assert_awaited_once_with(wait=True)
                self.assertTrue(ledger["runs"][0]["cleanup_verified"])
                self.assertFalse(ledger["runs"][0]["passed"])
                self.assertLessEqual(ledger["runs"][0]["reserved_or_upper_usd"],
                                     config.per_second("cpu-smoke") * config.CPU_TIMEOUT_SECONDS)


if __name__ == "__main__":
    unittest.main()
