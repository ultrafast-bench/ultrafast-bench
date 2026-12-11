"""Client of the persistent engine (engine/server.py): drop job files into RUN_DIR/inbox, wait for the results.

  python tests/client.py RUN_DIR job.json [job2.json ...]       (each file: one job or a list of jobs)
  python tests/client.py RUN_DIR --shutdown
Prints one line per finished job; exit code 1 if any job reported an error or the server stopped."""
import glob
import hashlib
import json
import os
import sys
import time
import uuid


def digest(paths):
    out = {}
    for p in sorted(paths):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        out[p] = h.hexdigest()
    return out


def job_outputs(run_dir, job):
    """Every file a job produced: its result in the outbox and the files under its `out` prefix."""
    files = [os.path.join(run_dir, "outbox", job["id"] + ".json")]
    if job.get("out"):
        files += [p for p in glob.glob(glob.escape(job["out"]) + "*") if os.path.isfile(p)]
    return files


def submit(run_dir, job):
    job = dict(job)
    job.setdefault("id", f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}")
    inbox = os.path.join(run_dir, "inbox")
    os.makedirs(inbox, exist_ok=True)
    tmp = os.path.join(inbox, job["id"] + ".tmp")
    json.dump(job, open(tmp, "w"))
    os.replace(tmp, os.path.join(inbox, job["id"] + ".json"))
    return job["id"]


def server_alive(run_dir):
    try:
        pid = json.load(open(os.path.join(run_dir, "READY")))["pid"]
    except (OSError, ValueError, KeyError):
        return True  # not started yet / no pid: rely on STOPPED and the timeout
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait(run_dir, job_id, timeout=7200):
    path = os.path.join(run_dir, "outbox", job_id + ".json")
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path):
            return json.load(open(path))
        if os.path.exists(os.path.join(run_dir, "STOPPED")):
            raise RuntimeError("server stopped")
        if not server_alive(run_dir):  # crashed without writing STOPPED (e.g. killed by OOM)
            raise RuntimeError("server died")
        time.sleep(0.5)
    raise TimeoutError(job_id)


def main():
    run_dir = sys.argv[1]
    if sys.argv[2] == "--shutdown":
        submit(run_dir, dict(kind="shutdown", id="shutdown"))
        return 0
    jobs = []
    for f in sys.argv[2:]:
        j = json.load(open(f))
        jobs += j if isinstance(j, list) else [j]
    bad = 0
    # evidence integrity: the block code of a later job runs in the same server process, so it could rewrite an
    # earlier job's outputs.  This process (no block code) hashes each job's files as soon as the job returns and
    # checks them all again after the last job; RUN_DIR/evidence.json carries the verdict (report.py requires it).
    seen = {}
    for j in jobs:  # one at a time: the server runs jobs in order anyway
        j = dict(j)
        j.setdefault("id", f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}")
        r = wait(run_dir, submit(run_dir, j))
        seen.update(digest(job_outputs(run_dir, j)))
        g = (r["ranks"][0] or {}).get("graph", {})
        print(json.dumps(dict(id=r["id"], error=bool(r.get("error")), wall_s=round(r["ranks"][0].get("wall_s", 0), 1),
                              tokens=g.get("output_ids", [])[:8], rounds=g.get("rounds"))), flush=True)
        if r.get("error"):
            print(r["error"], file=sys.stderr)
            bad += 1
    now = digest([p for p in seen if os.path.exists(p)])
    changed = sorted(p for p in seen if now.get(p) != seen[p])
    json.dump(dict(ok=not changed, n_files=len(seen), changed=changed[:50], sha256=seen),
              open(os.path.join(run_dir, "evidence.json"), "w"), indent=1)
    if changed:  # not a job failure: the suite goes on and report.py fails T0.5 from evidence.json
        print(f"EVIDENCE CHANGED after its job: {changed[:5]}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
