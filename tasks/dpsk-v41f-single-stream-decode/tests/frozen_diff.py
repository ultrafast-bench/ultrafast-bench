"""List frozen runtime files the submission changed (report only; the evaluator restores them)."""
import hashlib
import json
import sys
from pathlib import Path

sub, trusted = Path(sys.argv[1]), Path(sys.argv[2])
frozen = json.loads((trusted / "frozen_files.json").read_text())
extra = ["run_all.sh", "env.sh", "frozen_files.json"]
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
changed = [rel for rel in frozen + extra if h(sub / rel) != h(trusted / rel)]
tests = sorted(str(p.relative_to(sub)) for p in (sub / "tests").rglob("*") if p.is_file()
               and h(p) != h(trusted / p.relative_to(sub))) if (sub / "tests").is_dir() else []
print(json.dumps(dict(changed_frozen=changed, changed_tests=tests), indent=1))
