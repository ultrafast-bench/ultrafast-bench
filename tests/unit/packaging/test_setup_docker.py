"""Unit tests for `ufb setup` (src/ultrafast_bench/setup_docker.py)."""
from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path

from ultrafast_bench.setup_docker import plan_setup, render_site_toml, run_setup


class TestSetupDocker(unittest.TestCase):
    def test_fresh_host_plans_all_steps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            (root / "configs/sites").mkdir(parents=True)
            data = Path(td) / "data"

            steps = plan_setup(
                root=root,
                target_name="dsv41f",
                data_dir=data,
                site_name="my-host",
                image="ghcr.io/example/image@sha256:abc",
                image_present_fn=lambda _: False,
                weights_verified_fn=lambda *_: False,
            )
            by_name = {s.name: s for s in steps}
            self.assertEqual(
                [s.name for s in steps],
                [
                    "download-dataset",
                    "download-ckpt",
                    "restore-bundle",
                    "pull-image",
                    "build-task",
                    "build-weights-cache",
                    "write-site",
                ],
            )
            for name in ("download-dataset", "download-ckpt", "restore-bundle", "pull-image", "build-task", "build-weights-cache"):
                self.assertEqual(by_name[name].action, "run", name)
            self.assertEqual(by_name["write-site"].action, "write")
            self.assertIn("--repo-type", by_name["download-dataset"].command)
            self.assertIn("dataset", by_name["download-dataset"].command)
            self.assertEqual(by_name["pull-image"].command, ("docker", "pull", "ghcr.io/example/image@sha256:abc"))

    def test_idempotent_skips_completed_steps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            site_dir = root / "configs/sites"
            site_dir.mkdir(parents=True)
            (site_dir / "my-host.toml").write_text("hostnames = ['h']\n")

            data = Path(td) / "data"
            (data / "reference_data").mkdir(parents=True)
            (data / "reference_data/ref_short.json").write_text("{}")
            (data / "flashinfer_cubins/0.6.18").mkdir(parents=True)
            (data / "flashinfer_cubins/0.6.18/dummy.cubin").write_bytes(b"x")
            (data / "ckpt").mkdir(parents=True)
            (data / "ckpt/config.json").write_text("{}")
            (data / "ckpt/model-00001.safetensors").write_bytes(b"x")

            steps = plan_setup(
                root=root,
                target_name="dsv41f",
                data_dir=data,
                site_name="my-host",
                image="ghcr.io/example/image@sha256:abc",
                image_present_fn=lambda _: True,
                weights_verified_fn=lambda *_: True,
            )
            by_name = {s.name: s for s in steps}
            for name in ("download-dataset", "download-ckpt", "restore-bundle", "pull-image", "build-weights-cache", "write-site"):
                self.assertEqual(by_name[name].action, "skip", name)
            self.assertEqual(by_name["build-task"].action, "run")

    def test_rejects_invalid_or_example_site_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            data = Path(td) / "data"
            for bad in ("example", "../evil", "bad site"):
                with self.assertRaises(ValueError):
                    plan_setup(
                        root=root,
                        target_name="dsv41f",
                        data_dir=data,
                        site_name=bad,
                        image="img",
                    )

    def test_render_and_run_writes_valid_site_toml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            (root / "configs/sites").mkdir(parents=True)
            data = Path(td) / "data"
            ran: list[tuple[str, ...]] = []

            run_setup(
                root=root,
                target_name="dsv41f",
                data_dir=data,
                site_name="lab-4gpu",
                image="ghcr.io/example/image@sha256:abc",
                nsys_dir="/opt/nsight-systems-2026.2.1",
                skip_download=True,
                skip_pull=True,
                skip_task=True,
                skip_weights_cache=True,
                runner=lambda cmd, cwd: ran.append(cmd),
            )
            self.assertEqual(ran, [])
            site_file = root / "configs/sites/lab-4gpu.toml"
            self.assertTrue(site_file.is_file())
            parsed = tomllib.loads(site_file.read_text())
            self.assertEqual(parsed["harbor"], "harbor")
            self.assertEqual(parsed["agent_env"]["HTTPS_PROXY"], "http://127.0.0.1:3128")
            mounts = parsed["mounts"]["dsv41f"]
            self.assertEqual(mounts["USB_HOST_CKPT"], str(data / "ckpt"))
            self.assertEqual(mounts["USB_HOST_REF"], str(data / "reference_data"))
            self.assertEqual(mounts["USB_HOST_WCACHE"], str(data / "weights_cache"))
            self.assertEqual(mounts["USB_HOST_CUBINS"], str(data / "flashinfer_cubins/0.6.18"))
            self.assertEqual(mounts["USB_HOST_NSYS"], "/opt/nsight-systems-2026.2.1")

    def test_dry_run_makes_no_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            (root / "configs/sites").mkdir(parents=True)
            data = Path(td) / "data"
            ran: list[tuple[str, ...]] = []

            run_setup(
                root=root,
                target_name="dsv41f",
                data_dir=data,
                site_name="my-host",
                image="ghcr.io/example/image@sha256:abc",
                dry_run=True,
                runner=lambda cmd, cwd: ran.append(cmd),
                image_present_fn=lambda _: False,
                weights_verified_fn=lambda *_: False,
            )
            self.assertEqual(ran, [])
            self.assertFalse((root / "configs/sites/my-host.toml").exists())

    def test_render_site_toml_comments_nsys_when_absent(self) -> None:
        txt = render_site_toml(
            site_name="my-host",
            target_name="dsv41f",
            data_dir=Path("/data/ufb"),
            hostname="gpu-01",
            nsys_dir=None,
        )
        parsed = tomllib.loads(txt)
        self.assertEqual(parsed["hostnames"], ["gpu-01"])
        self.assertNotIn("USB_HOST_NSYS", parsed["mounts"]["dsv41f"])
        self.assertIn("# USB_HOST_NSYS =", txt)


if __name__ == "__main__":
    unittest.main()
