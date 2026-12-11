import io
import json
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from ultrafast_bench.modal import stage_hf


class StageHFTests(unittest.TestCase):
    def test_plan_for_smoke_is_pennies_and_uses_no_gpu(self):
        args = stage_hf.parser().parse_args([
            "--volume", "ufb-smoke",
            "--allow-pattern", "MANIFEST.json",
            "--skip-model", "--skip-restore",
            "--cpu", "4", "--memory-mib", "8192", "--timeout", "300",
            "--plan",
        ])
        plan = stage_hf.build_plan(args)
        self.assertEqual(plan["volume"], "ufb-smoke")
        self.assertEqual(len(plan["steps"]), 1)
        self.assertIsNone(plan["steps"][0]["gpu"])
        self.assertLess(plan["estimated_total_usd"], 0.05)

    def test_plan_with_weights_cache_includes_gpu_builder_step(self):
        args = stage_hf.parser().parse_args([
            "--volume", "ufb-data",
            "--build-weights-cache",
            "--image", "ghcr.io/example/ultrafast-bench:dsv41f",
            "--plan",
        ])
        plan = stage_hf.build_plan(args)
        self.assertEqual([s["step"] for s in plan["steps"]], ["hf_to_volume", "build_weights_cache"])
        self.assertIsNone(plan["steps"][0]["gpu"])
        self.assertEqual(plan["steps"][1]["gpu"], f"{stage_hf.config.GPU_TYPE}:4")

    def test_build_weights_cache_requires_image(self):
        args = stage_hf.parser().parse_args(["--volume", "ufb-data", "--build-weights-cache"])
        with self.assertRaises(ValueError):
            stage_hf.run_stage(args)

    def test_run_stage_executes_sandbox_and_returns_receipt(self):
        fake_modal = types.ModuleType("modal")
        fake_app = MagicMock(name="app")
        fake_vol = MagicMock(name="vol")
        fake_vol.object_id = "vo-test123"
        fake_vol.listdir.return_value = [
            types.SimpleNamespace(path="MANIFEST.json", size=1234),
            types.SimpleNamespace(path="restore.sh", size=567),
        ]
        fake_image = MagicMock(name="img")
        fake_image.pip_install.return_value = fake_image
        fake_image.env.return_value = fake_image

        fake_proc = MagicMock(name="proc")
        fake_proc.stdout = iter(['STAGE_HF_RESULT {"dataset_repo": "demo/ds", "total_seconds": 3.2}\n'])
        fake_proc.wait.return_value = 0

        fake_box = MagicMock(name="box")
        fake_box.exec.return_value = fake_proc

        fake_modal.App = MagicMock(lookup=MagicMock(return_value=fake_app))
        fake_modal.Volume = MagicMock(from_name=MagicMock(return_value=fake_vol))
        fake_modal.Image = MagicMock(debian_slim=MagicMock(return_value=fake_image))
        fake_modal.Secret = MagicMock(from_name=MagicMock(return_value="hf-sec"))
        fake_modal.Sandbox = MagicMock(create=MagicMock(return_value=fake_box))

        args = stage_hf.parser().parse_args([
            "--volume", "ufb-smoke",
            "--dataset-repo", "demo/ds",
            "--allow-pattern", "MANIFEST.json",
            "--skip-model", "--skip-restore",
            "--hf-secret", "my-hf-secret",
        ])
        with patch.dict(sys.modules, {"modal": fake_modal}), patch.object(sys, "stdout", io.StringIO()):
            receipt = stage_hf.run_stage(args)

        self.assertEqual(receipt["volume"], "ufb-smoke")
        self.assertEqual(receipt["volume_id"], "vo-test123")
        self.assertEqual(receipt["files_count"], 2)
        self.assertEqual(receipt["total_bytes"], 1801)
        self.assertEqual(receipt["stage"]["dataset_repo"], "demo/ds")
        fake_box.terminate.assert_called_once_with(wait=True)
        fake_modal.Secret.from_name.assert_called_once_with(
            "my-hf-secret", environment_name="main", required_keys=["HF_TOKEN"]
        )


if __name__ == "__main__":
    unittest.main()
