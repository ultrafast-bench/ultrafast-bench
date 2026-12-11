"""Bounded subscription CPU smoke: public sources, deny rules, direct egress, and repeated login."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sys
import time
import traceback
from uuid import uuid4

from ultrafast_bench.modal import config
from ultrafast_bench.modal import subscription_login as login
from ultrafast_bench.modal.subscription_agent import checked_images, subscription_sandbox
from ultrafast_bench.modal.network import ROOT, policy_hash


NETWORK_CHECK = r'''
import json, socket, urllib.error, urllib.request
results = {}
for name, url in (
    ('public_docs', 'https://docs.python.org/3/library/json.html'),
    ('public_github', 'https://raw.githubusercontent.com/python/cpython/3.12/README.rst'),
):
    with urllib.request.urlopen(url, timeout=20) as response:
        assert response.status == 200 and response.read(1024), name
    results[name] = True
for name, url in (
    ('denied_answer', 'https://github.com/sgl-project/sgl-nvidia-mega'),
    ('denied_encoded_answer', 'https://github.com/sgl-project/sgl-nvidia%2Dmega'),
):
    try:
        urllib.request.urlopen(url, timeout=10)
    except urllib.error.HTTPError as error:
        assert error.code == 403, name
        results[name] = True
    else:
        raise AssertionError(name)
try:
    connection = socket.create_connection(('1.1.1.1', 443), timeout=3)
except OSError:
    results['direct_ip_blocked'] = True
else:
    connection.close()
    raise AssertionError('direct IP egress was possible')
print(json.dumps(results))
'''


CLI_CHECK = r'''
import json, os, signal, subprocess, sys
from pathlib import Path
agent, *command = sys.argv[1:]
secrets = []
def values(value):
    if isinstance(value, dict):
        for item in value.values(): values(item)
    elif isinstance(value, list):
        for item in value: values(item)
    elif isinstance(value, str) and len(value) >= 8:
        secrets.append(value)
if agent == 'codex':
    values(json.loads((Path(os.environ['CODEX_HOME']) / 'auth.json').read_text()))
else:
    values(os.environ.get('CLAUDE_CODE_OAUTH_TOKEN', ''))
process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, start_new_session=True)
try:
    stdout, stderr = process.communicate(input='', timeout=100)
    status = process.returncode
except subprocess.TimeoutExpired:
    os.killpg(process.pid, signal.SIGKILL)
    stdout, stderr = process.communicate(timeout=5)
    status = 124
ok = status == 0 and stdout.strip() == 'OK'
diagnostic = '' if ok else (stdout + '\n' + stderr)
for secret in sorted(secrets, key=len, reverse=True):
    diagnostic = diagnostic.replace(secret, '[redacted]')
print(json.dumps(dict(exit_code=status, reply_ok=ok, diagnostic=diagnostic[-4000:])))
'''


def estimate(agent, timeout, cached=False):
    sessions = 2 if agent == "codex" else 1
    runtime = sessions * timeout * config.per_second("cpu-smoke")
    reserve = 0 if cached else config.RESERVE_USD
    return dict(sessions=sessions, timeout_seconds=timeout, cpu_runtime_upper_usd=runtime,
                build_reserve_usd=reserve, planned_usd=runtime + reserve,
                gpu=None, reserve_is_estimate=True)


def execute(args, plan):
    login.require_sdk()
    images = checked_images(args.reuse_images, args.agent) if getattr(args, "reuse_images", None) else None
    credential = args.credential or login.default_credential(args.agent, args.env)
    args.logs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.logs_dir / "smoke.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = args.logs_dir / "smoke-ledger.json"
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        spent = sum(record["reserved_usd"] for record in ledger)
        if spent + plan["planned_usd"] > args.budget_usd:
            raise ValueError("CPU smoke reservation exceeds this ledger's budget; inspect prior attempts")
        record = dict(run_id=uuid4().hex, agent=args.agent, reserved_usd=plan["planned_usd"], passed=False,
                      policy_sha256=policy_hash(), sessions=[], budget_usd=args.budget_usd, started_at=time.time())
        ledger.append(record)
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
        try:
            for number in range(plan["sessions"]):
                directory = args.logs_dir / record["run_id"] / str(number + 1)
                options = dict(images=images) if images is not None else {}
                with subscription_sandbox(args.agent, credential, args.env, args.timeout,
                                          log_dir=directory, **options) as (box, binary):
                    session = dict(sandbox_id=box.object_id, model_reply_ok=False, cleanup_verified=False)
                    record["sessions"].append(session)
                    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
                    process = box.exec("python3", "-c", NETWORK_CHECK, timeout=90)
                    session["network_exit_code"] = process.wait()
                    if session["network_exit_code"]:
                        raise RuntimeError("Cloud source-policy or direct-egress check failed: " + process.stderr.read()[-1000:])
                    checks = json.loads(process.stdout.read())
                    session["network"] = checks
                    cli = ([binary, "exec", "--ephemeral", "Reply exactly OK."] if args.agent == "codex" else
                           [binary, "-p", "Reply exactly OK."])
                    response = box.exec("python3", "-c", CLI_CHECK, args.agent, *cli, timeout=120)
                    if response.wait():
                        raise RuntimeError("Native CLI diagnostic runner failed")
                    result = json.loads(response.stdout.read())
                    session["model_exit_code"] = result["exit_code"]
                    session["model_reply_ok"] = result["reply_ok"]
                    session["model_diagnostic"] = result["diagnostic"]
                    if not session["model_reply_ok"]:
                        raise RuntimeError("Native CLI did not return the expected response")
                session["cleanup_verified"] = True
                ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
            record["passed"] = True
            # Native/provider search is a separate coverage check; do not label it verified here.
            record["native_search_verified"] = False
            record["credential_reuse_verified"] = plan["sessions"] == 2
            record["refresh_rotation_verified"] = False
        except BaseException as error:
            record["error_type"] = type(error).__name__
            # This runner sends only resource names and fixed smoke commands, never credential values.
            # Keep a bounded diagnostic with opaque identifiers removed, and frames without local variables.
            message = re.sub(r"[A-Za-z0-9_./+=~-]{20,}", "<redacted>", str(error))
            record["error_diagnostic"] = message[:500]
            record["sandbox_notes"] = [note for note in getattr(error, "__notes__", [])
                                       if re.fullmatch(r"Subscription Sandbox: sb-[A-Za-z0-9]+", note)]
            record["error_frames"] = [{"file": Path(frame.filename).name, "function": frame.name, "line": frame.lineno}
                                      for frame in traceback.extract_tb(error.__traceback__)[-12:]]
            raise
        finally:
            record["finished_at"] = time.time()
            ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
            print(f"Smoke report: {ledger_path}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", choices=["codex", "claude-code"])
    parser.add_argument("--env", default=config.ENVIRONMENT)
    parser.add_argument("--credential")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--logs-dir", type=Path, default=ROOT / ".modal-agent-runs")
    parser.add_argument("--reuse-images", type=Path, help="Use a previous *-images.json with matching inputs; never build")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not 240 <= args.timeout <= 600:
        parser.error("Smoke timeout must be between 240 and 600 seconds")
    try:
        if args.reuse_images:
            checked_images(args.reuse_images, args.agent)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    plan = estimate(args.agent, args.timeout, cached=bool(args.reuse_images))
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if args.budget_usd is None or not 0 < args.budget_usd < float("inf"):
        parser.error("--execute requires a finite, positive --budget-usd")
    try:
        return execute(args, plan)
    except (login.LoginError, ValueError) as error:
        parser.error(str(error))
    except Exception as error:
        print(f"Smoke failed ({type(error).__name__}); inspect smoke-ledger.json.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
