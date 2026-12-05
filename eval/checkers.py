"""Answer checkers (S2.2, D14): maths (Math-Verify), multiple choice, code (sandboxed subprocess), logic (Reasoning Gym).

R5: model-written code runs only where no network is reachable and with a time limit. On Linux we
use `unshare -rn` (new network namespace); anywhere else the run is refused unless
TT_ALLOW_UNSANDBOXED=1 (tests only; the instance must pass `sandbox_ok()` for real).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid


# ---- maths -------------------------------------------------------------------------------
def extract_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += (text[k] == "{") - (text[k] == "}")
        if depth == 0:
            return text[j + 1:k].strip()
    return None


def check_math(response: str, gold: str) -> bool:
    from math_verify import parse, verify
    pred = extract_boxed(response)
    if pred is None:
        return False
    kw = {"parsing_timeout": None} if os.name == "nt" else {}      # Math-Verify's default timeout needs signals/fork
    vkw = {"timeout_seconds": None} if os.name == "nt" else {}      # (Windows = local CPU tests only)
    try:
        return bool(verify(parse(f"${gold}$", **kw), parse(f"${pred}$", **kw), **vkw))
    except Exception:
        return False


# ---- multiple choice ---------------------------------------------------------------------
def check_mc(response: str, gold: str) -> bool:
    m = re.findall(r"answer\s*(?:is|:)?\s*\(?([A-J])\)?\b", response, flags=re.I) or \
        re.findall(r"\\boxed\{\(?([A-J])\)?\}", response)
    return bool(m) and m[-1].upper() == gold.strip().upper()


# ---- code --------------------------------------------------------------------------------
def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


def sandbox_prefix() -> list[str] | None:
    if sys.platform.startswith("linux") and shutil.which("unshare"):
        for flags in (["-rnpf", "--kill-child"], ["-rn"]):    # prefer a PID namespace: every descendant dies with the job
            if subprocess.run(["unshare", *flags, "true"], capture_output=True).returncode == 0:
                return ["unshare", *flags]
    return None


def docker_cmd(image: str, workdir: str, name: str = "tt-sandbox", timeout: float = 10.0) -> list[str]:
    """Container run line (Dockerfile.sandbox): no network, read-only root, no capabilities, process/memory/CPU caps, unprivileged user,
    the program directory mounted read-only. NOT RUN anywhere yet (no Docker in the CPU-only environment); the command is unit-tested."""
    return ["docker", "run", "--rm", "-i", "--init", "--name", name, "--network", "none", "--read-only", "--tmpfs", "/tmp",
            "--cap-drop", "ALL", "--pids-limit", "64", "--memory", "4g", "--cpus", "1", "--ulimit", "cpu=30", "--user", "65534",
            "-v", f"{workdir}:/work:ro", image, "timeout", "-s", "KILL", str(int(timeout) + 1), "python", "-I", "/work/prog.py"]


def _docker_cleanup(name: str) -> None:
    """Killing the `docker run` client does NOT stop the container: kill and remove it by name."""
    for c in (["docker", "kill", name], ["docker", "rm", "-f", name]):
        try:
            subprocess.run(c, capture_output=True, timeout=20)
        except Exception:
            pass


def docker_image() -> str | None:
    return os.environ.get("TT_SANDBOX_IMAGE") if shutil.which("docker") else None


def sandbox_ok() -> bool:
    return docker_image() is not None or sandbox_prefix() is not None or os.environ.get("TT_ALLOW_UNSANDBOXED") == "1"


def _limits():
    """Linux only (runs in the child before exec): CPU, memory, file size, no core dumps."""
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _run(code: str, stdin: str, timeout: float) -> tuple[bool, str]:
    """Runs model-written code: empty environment (no tokens/keys), temp cwd, rlimits (no NPROC: it can fail spuriously for a shared uid; the PID namespace covers runaway forks), own process group
    killed on timeout, and no network where `unshare -rn` works. This is NOT a full sandbox (no filesystem
    isolation): on the instance, run the whole job in a container or under bubblewrap as an unprivileged user (TODO S2)."""
    if not sandbox_ok():
        raise RuntimeError("R5: no network-isolated sandbox available; refusing to run model-written code")
    posix = os.name == "posix"
    env = {} if posix else {k: os.environ[k] for k in ("SystemRoot",) if k in os.environ}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        open(path, "w", encoding="utf-8").write(code)
        img = docker_image()
        if img:
            env = dict(os.environ)                  # for the docker client only: nothing of it reaches the container
            os.chmod(d, 0o755)
            os.chmod(path, 0o644)
        name = f"tt-{uuid.uuid4().hex[:12]}"
        cmd = docker_cmd(img, d, name, timeout) if img else (sandbox_prefix() or []) + [sys.executable, "-I", path]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             cwd=d, env=env, start_new_session=posix, preexec_fn=_limits if posix else None)
        try:
            out, _ = p.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired:
            if img:
                _docker_cleanup(name)
            if posix:
                import signal
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
            try:                                   # bounded drain: a descendant that escaped the group could hold the pipes open
                p.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                p.stdout.close(), p.stderr.close(), p.stdin.close()
                p.wait(timeout=5)
            return False, "timeout"
        return p.returncode == 0, out


def _same(a: str, b: str) -> bool:
    return a.split() == b.split()


def check_code(response: str, tests: list[dict], timeout: float = 10.0) -> bool:
    """tests: {'type':'stdin','input':str,'output':str} or {'type':'call','fn':str,'args':list,'expected':json,'alt':json (optional)}."""
    code = extract_code(response)
    if code is None or not tests:
        return False
    for t in tests:
        if t["type"] == "stdin":
            ok, out = _run(code, t["input"], timeout)
            if not ok or not _same(out, t["output"]):
                return False
        else:
            wrapper = (code + "\nimport json, sys\n_a = json.loads(sys.stdin.read())\n"
                       f"_f = globals().get({t['fn']!r}) or getattr(Solution(), {t['fn']!r})\n"
                       "print(json.dumps(_f(*_a)))\n")
            ok, out = _run(wrapper, json.dumps(t["args"]), timeout)
            if not ok:
                return False
            try:
                got = json.loads(out)
                if got != t["expected"] and not (t.get("alt") is not None and got == t["alt"]):     # TACO accepts outputs or outputs[0]
                    return False
            except Exception:
                return False
    return True


# ---- logic (Reasoning Gym built-in verifiers; training data only) --------------------------
def check_logic(task: str, entry: dict, answer: str) -> bool:
    import reasoning_gym as rg
    from reasoning_gym.utils import extract_answer
    extracted = extract_answer(answer)                    # Reasoning Gym verifies the bare answer, not the whole reply
    if extracted is None:
        return False
    return float(rg.get_score_answer_fn(task)(extracted, entry)) >= 1.0


def check(domain: str, response: str, item: dict) -> bool:
    if domain == "math":
        return check_math(response, item["gold"])
    if domain == "mc":
        return check_mc(response, item["gold"])
    if domain == "code":
        return check_code(response, item["tests"])
    if domain == "logic":
        return check_logic(item["task"], item["entry"], response)
    raise ValueError(domain)
