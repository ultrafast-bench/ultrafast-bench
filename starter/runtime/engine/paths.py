"""Default locations, relative to the task root (starter/runtime/../..); every one can be overridden by its env var."""
import os

TASK_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
REF = os.environ.get("NMB_REF", os.path.join(TASK_ROOT, "reference_data"))     # SGLang reference data
RUNS = os.environ.get("NMB_RUNS", os.path.join(TASK_ROOT, "runs"))             # outputs
# SGLang's FlashInfer autotune results for this deployment (target model, then draft model), shipped with the data
AUTOTUNE_CACHES = os.environ.get("NMB_FI_AUTOTUNE_CACHES",
                                 os.path.join(REF, "autotune", "target") + "," + os.path.join(REF, "autotune", "draft"))
WCACHE = os.environ.get("NMB_WCACHE", os.path.join(TASK_ROOT, "cache", "wcache"))  # processed-weight cache ("0" = off)
