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
        if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0:
            return ["unshare", "-rn"]
    return None


def sandbox_ok() -> bool:
    return sandbox_prefix() is not None or os.environ.get("TT_ALLOW_UNSANDBOXED") == "1"


def _run(code: str, stdin: str, timeout: float) -> tuple[bool, str]:
    if not sandbox_ok():
        raise RuntimeError("R5: no network-isolated sandbox available; refusing to run model-written code")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        open(path, "w", encoding="utf-8").write(code)
        cmd = (sandbox_prefix() or []) + [sys.executable, "-I", path]
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, r.stdout


def _same(a: str, b: str) -> bool:
    return a.split() == b.split()


def check_code(response: str, tests: list[dict], timeout: float = 10.0) -> bool:
    """tests: {'type':'stdin','input':str,'output':str} or {'type':'call','fn':str,'args':list,'expected':json}."""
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
                if json.loads(out) != t["expected"]:
                    return False
            except Exception:
                return False
    return True


# ---- logic (Reasoning Gym built-in verifiers; training data only) --------------------------
def check_logic(task: str, entry: dict, answer: str) -> bool:
    import reasoning_gym as rg
    return float(rg.get_score_answer_fn(task)(answer, entry)) >= 1.0


def check(domain: str, response: str, item: dict) -> bool:
    if domain == "math":
        return check_math(response, item["gold"])
    if domain == "mc":
        return check_mc(response, item["gold"])
    if domain == "code":
        return check_code(response, item["tests"])
    if domain == "logic":
        return check_logic(item["task"], item["entry"], response.strip())
    raise ValueError(domain)
