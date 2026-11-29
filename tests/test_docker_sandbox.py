"""Docker sandbox behaviour for MODEL-WRITTEN code (R5). WRITTEN BUT NEVER RUN: Docker is not installed in the development
environment, so these tests skip here. Run them on any machine with Docker before trusting the container path:
    python -m pytest tests/test_docker_sandbox.py -q
Each test uses the real checker (eval.checkers.check_code) with TT_SANDBOX_IMAGE set, so it exercises docker_cmd, the unique
container name, the kill-by-name cleanup and the in-container limits together."""
import os
import shutil
import subprocess
import time

import pytest

from eval import checkers as ck
from tt.common import ROOT

pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="Docker not installed (these tests have never been run)")
OK = [{"type": "stdin", "input": "", "output": "ok"}]


def prog(body: str) -> str:
    return "```python\n" + body + "\n```"


@pytest.fixture(scope="module", autouse=True)
def image():
    subprocess.run(["docker", "build", "-f", "Dockerfile.sandbox", "-t", "thinktrim-sandbox-test", "."], cwd=ROOT, check=True)
    old = os.environ.get("TT_SANDBOX_IMAGE")
    os.environ["TT_SANDBOX_IMAGE"] = "thinktrim-sandbox-test"
    yield
    if old is None:
        os.environ.pop("TT_SANDBOX_IMAGE", None)
    else:
        os.environ["TT_SANDBOX_IMAGE"] = old


def leftover_containers() -> str:
    return subprocess.run(["docker", "ps", "-a", "--filter", "name=tt-", "-q"], capture_output=True, text=True).stdout.strip()


def test_normal_program_passes():
    assert ck.check_code(prog("print('ok')"), OK) is True
    assert leftover_containers() == ""


def test_infinite_loop_is_killed_and_container_is_gone():
    t0 = time.time()
    assert ck.check_code(prog("while True: pass"), OK, timeout=3) is False
    assert time.time() - t0 < 40
    assert leftover_containers() == ""


def test_network_attempt_fails():
    body = "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    print('connected')\nexcept OSError:\n    print('ok')"
    assert ck.check_code(prog(body), OK) is True          # 'ok' is printed only if the connection FAILED


def test_write_to_disk_fails():
    body = ("try:\n    open('/work/x', 'w')\n    print('wrote')\nexcept OSError:\n"
            "    try:\n        open('/etc/x', 'w')\n        print('wrote')\n    except OSError:\n        print('ok')")
    assert ck.check_code(prog(body), OK) is True


def test_fork_bomb_is_contained():
    body = ("import os, time\nn = 0\nwhile True:\n    try:\n        if os.fork() == 0:\n            time.sleep(60)\n            os._exit(0)\n"
            "        n += 1\n    except OSError:\n        break\nprint('ok' if n < 200 else 'bomb')")
    t0 = time.time()
    assert ck.check_code(prog(body), OK, timeout=20) is True          # the 64-process limit stops it
    assert time.time() - t0 < 60
    assert leftover_containers() == ""
