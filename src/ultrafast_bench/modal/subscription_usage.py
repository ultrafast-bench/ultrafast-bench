"""Export only counters from the native CLI logs appended during this subscription run."""
import json
import os
from pathlib import Path
import sys

from ultrafast_bench.usage.llm_usage import claude_records, codex_records, summarize


SNAPSHOT = Path("/tmp/usb-subscription-usage-offsets.json")


def paths(agent):
    root = (Path(os.environ["CODEX_HOME"]) / "sessions" if agent == "codex" else
            Path(os.environ.get("CLAUDE_CONFIG_DIR", "/root/.claude")) / "projects")
    return list(root.rglob("*.jsonl"))


def main():
    mode, agent = sys.argv[1:]
    files = paths(agent)
    if mode == "snapshot":
        SNAPSHOT.write_text(json.dumps({str(path): path.stat().st_size for path in files}))
        SNAPSHOT.chmod(0o600)
        return
    offsets = json.loads(SNAPSHOT.read_text())
    records = codex_records(files, offsets=offsets) if agent == "codex" else claude_records(files, offsets=offsets)
    report = summarize(records, basis="subscription_api_equivalent")
    report["evidence"] = "native CLI logs; not an actual subscription invoice"
    print(json.dumps(report))


if __name__ == "__main__":
    main()
