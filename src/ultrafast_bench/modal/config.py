"""Single owner of the bounded Modal smoke workload and its cost envelope."""
import os

ENVIRONMENT = "main"
SDK_VERSION = "1.6.4"
GPU_COUNT = 4
GPU_TYPE = os.environ.get("UFB_MODAL_GPU", "GPU")
GPU = f"{GPU_TYPE}:{GPU_COUNT}"
CPU_LIMIT = 16
CPU_REQUEST = CPU_LIMIT
MEMORY_LIMIT_MIB = 512 * 1024
MEMORY_REQUEST_MIB = MEMORY_LIMIT_MIB
# Remaining budget after the first GPU run: keep another full reservation below $20.
GPU_TIMEOUT_SECONDS = 950
WORK_SECONDS = 900
MAX_RUNTIME_COMPILE_SECONDS = 15
CPU_TIMEOUT_SECONDS = 300
VERIFY_TIMEOUT_SECONDS = 3600
BUDGET_USD = 20.0
# Covers registry import/image build, connectivity probes, and accounting delay.
RESERVE_USD = 1.5
RATES = dict(gpu=0.001972, cpu=0.00003942, memory_gib=0.00000667)


def resources(mode):
    if mode == "gpu-smoke":
        return dict(cpu=(CPU_REQUEST, CPU_LIMIT), memory=(MEMORY_REQUEST_MIB, MEMORY_LIMIT_MIB),
                    gpu=GPU, timeout=GPU_TIMEOUT_SECONDS)
    return dict(cpu=(0.125, 4 if mode == "verify-inputs" else 2),
                memory=(128, 8192 if mode == "verify-inputs" else 4096),
                timeout=VERIFY_TIMEOUT_SECONDS if mode == "verify-inputs" else CPU_TIMEOUT_SECONDS)


def per_second(mode):
    r = resources(mode)
    return (RATES["gpu"] * GPU_COUNT if r.get("gpu") else 0) + (
        RATES["cpu"] * r["cpu"][1] + RATES["memory_gib"] * r["memory"][1] / 1024)
