"""Keep SGLang's scheduling / execution / distributed layers out of the process (T1).

A few kernel-wrapper modules under sglang.kernels (and the small sglang.srt helpers they use) import names
from sglang.srt.{distributed, model_executor, ...} at module import time.  Those packages are replaced by
stand-in modules: the handful of configuration switches the kernel wrappers actually read get explicit
values (all "off" for this deployment, same values SGLang uses here), and every other name is a fail-loud
placeholder that raises if it is ever called — so the real scheduler / model runner / process-group code is
never imported, and a hidden runtime dependency would surface as an error instead of silently running.
Must be imported before any sglang module."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types
from contextlib import nullcontext

HEAVY = ("sglang.srt.distributed", "sglang.srt.model_executor", "sglang.srt.managers", "sglang.srt.mem_cache",
         "sglang.srt.speculative", "sglang.srt.entrypoints", "sglang.srt.disaggregation",
         "sglang.srt.layers.attention.dsa")

# switches read by kernel wrappers; values = SGLang's for this deployment
EXPLICIT = {
    "sglang.srt.distributed.device_communicators.pynccl_allocator": dict(
        use_symmetric_memory=lambda group_coordinator=None, disabled=False: nullcontext()),  # enable_symm_mem off
    "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph": dict(
        is_in_breakable_cuda_graph=lambda: False),
    "sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph": dict(
        is_in_tc_piecewise_cuda_graph=lambda: False),
    "sglang.srt.layers.attention.dsa.utils": dict(
        is_dsa_prefill_cp_interleave=lambda: False, is_dsa_prefill_cp_round_robin_split=lambda: False),  # no CP
}
USED = set()  # placeholders that were actually called (should stay empty)


class _Missing:
    """Placeholder for an execution-layer name: importable, subclassable, but raises when used."""

    def __init__(self, qual):
        self._qual = qual

    def __call__(self, *a, **k):
        USED.add(self._qual)
        raise RuntimeError(f"{self._qual} belongs to SGLang's execution layer and is not available in this runtime")

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        USED.add(f"{self._qual}.{n} (attribute read)")
        return _Missing(f"{self._qual}.{n}")

    def __mro_entries__(self, bases):
        return (object,)

    def __bool__(self):
        USED.add(f"{self._qual} (truth test)")
        return False


def _make(name):
    m = types.ModuleType(name)
    m.__path__ = []  # package-like, so submodule imports also come here
    m.__nmb_stub__ = True
    m.__dict__.update(EXPLICIT.get(name, {}))
    m.__getattr__ = lambda n, _q=name: _Missing(f"{_q}.{n}") if not n.startswith("__") else (_ for _ in ()).throw(
        AttributeError(n))
    return m


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(HEAVY) or fullname in EXPLICIT:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _make(spec.name)

    def exec_module(self, module):
        pass


if not any(isinstance(f, _Finder) for f in sys.meta_path):
    loaded = [m for m in sys.modules if m.startswith(HEAVY)]
    assert not loaded, f"execution-layer modules already imported: {loaded[:5]}"
    sys.meta_path.insert(0, _Finder())
