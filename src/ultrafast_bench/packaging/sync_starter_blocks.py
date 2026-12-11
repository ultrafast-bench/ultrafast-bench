"""Regenerate (or --check) starter/runtime/tests/fp32ref/starter_blocks.py from starter/runtime/engine/blocks.py.

The block precision gate (tests/block_gate.py) compares a submission against this frozen copy of the starter blocks,
which uses the frozen kern_rt instead of the editable kern.py.  Run after changing the starter blocks; the task
build (scripts/build/build_harbor_task.sh) runs --check.
"""
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[3] / "starter" / "runtime"
HDR = ("# Frozen copy of the starter's engine/blocks.py: the reference implementation of the block precision gate T10\n"
       "# (tests/block_gate.py).  Identical to the shipped engine/blocks.py except that it imports the frozen kern_rt.\n"
       "# Regenerate with tools/sync_starter_blocks.py when the starter blocks change.\n")


def render():
    s = (RT / "engine" / "blocks.py").read_text()
    old = "from . import kern as K\n"
    assert s.count(old) == 1, "engine/blocks.py must import kern exactly once as K"
    return HDR + s.replace(old, "from . import kern_rt as K  # frozen kernels: this copy is the starter as shipped, "
                                "not the editable kern.py\n", 1)


if __name__ == "__main__":
    dst = RT / "tests" / "fp32ref" / "starter_blocks.py"
    if "--check" in sys.argv:
        ok = dst.exists() and dst.read_text() == render()
        print("starter_blocks.py", "in sync" if ok else "OUT OF SYNC (run src/ultrafast_bench/packaging/sync_starter_blocks.py)")
        sys.exit(0 if ok else 1)
    dst.write_text(render())
    print("wrote", dst)
