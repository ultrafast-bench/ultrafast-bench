"""Build an additional harness layer without modifying the base image or task."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

from ultrafast_bench import ROOT
from ultrafast_bench.runners.command_harness import specification


def version_check(profile):
    script = ("import re,subprocess,sys; "
              f"p=subprocess.run(['bash','-c',{profile['check']!r}],capture_output=True,text=True); "
              f"ok=p.returncode==0 and re.search(r'(?<![\\w.])v?' + re.escape({profile['version']!r}) + r'(?![\\w.])',p.stdout); "
              "sys.exit(0 if ok else 'Harness check failed or version differs from profile')")
    return "python3 -c " + shlex.quote(script)


def install_commands(profile):
    specification(profile)
    commands = list(profile.get("install", []))
    if profile.get("source") == "npm":
        package = profile.get("npm", "")
        if not re.search(r"@\d+\.\d+\.\d+(?:[-+][\w.-]+)?$", package):
            raise ValueError("Pin the npm package to an exact version")
        commands.insert(0, "npm install -g --no-fund --no-audit " + shlex.quote(package))
    return commands


def directory(profile):
    if profile.get("source") != "dir":
        return None
    from ultrafast_bench.cli import ROOT, check_harness_dir, expand
    path = Path(expand(profile["dir"])).expanduser()
    path = (path if path.is_absolute() else ROOT / path).resolve()
    errors = check_harness_dir(str(path))
    if errors:
        raise ValueError("; ".join(errors))
    return path


def docker_image(profile, base):
    from ultrafast_bench.cli import tree_sha256
    source = directory(profile)
    identity = json.loads(subprocess.check_output(["docker", "image", "inspect", base]))[0]["Id"]
    fingerprint = hashlib.sha256(json.dumps(dict(profile=profile, base=identity,
                                                 directory_sha256=tree_sha256(str(source))[1] if source else None),
                                           sort_keys=True).encode()).hexdigest()[:24]
    return "ultraspeed-bench/command-harness:" + fingerprint


def build_docker(profile, base):
    image = docker_image(profile, base)
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return image
    commands = install_commands(profile)
    source = directory(profile)
    with tempfile.TemporaryDirectory(prefix="usb-harness-build-") as temporary:
        context = Path(temporary)
        lines = [f"FROM {base}", 'ENV PATH="/opt/harness/bin:${PATH}"']
        shutil.copy2(ROOT / "scripts/run/codex_stdio.sh", context / "usb-codex")
        lines += ["COPY usb-codex /usr/local/bin/usb-codex", "RUN chmod 755 /usr/local/bin/usb-codex"]
        if source:
            shutil.copytree(source, context / "harness", symlinks=True)
            lines.append("COPY harness/ /opt/harness/")
        for command in [*commands, version_check(profile)]:
            lines.append("RUN " + json.dumps(["bash", "-e", "-c", command]))
        (context / "Dockerfile").write_text("\n".join(lines) + "\n")
        subprocess.run(["docker", "build", "--tag", image, str(context)], check=True)
    return image


def prepare_task(source, destination, image):
    """The original task, payload and base image are never edited."""
    source, destination = Path(source), Path(destination)
    shutil.copytree(source, destination, symlinks=True)
    path = destination / "environment/Dockerfile"
    text, count = re.subn(r"(?m)^FROM [^\n]+$", "FROM " + image, path.read_text(), count=1)
    if count != 1:
        raise ValueError("Task Dockerfile has no base image")
    if path.is_symlink():
        path.unlink()
    path.write_text(text)
    import yaml
    compose = destination / "environment/docker-compose.yaml"
    if compose.exists():
        data = yaml.safe_load(compose.read_text())
        data["services"]["main"].update(network_mode="none", cap_drop=["NET_RAW", "NET_ADMIN"],
                                         security_opt=["no-new-privileges:true"])
        data["services"]["main"]["volumes"] = [mount for mount in data["services"]["main"].get("volumes", [])
                                                  if not isinstance(mount, dict) or mount.get("target") != "/opt/harness"]
        if compose.is_symlink():
            compose.unlink()
        compose.write_text(yaml.safe_dump(data, sort_keys=False))
    return destination
