"""Where editions are prepared and run: this computer, or a rented Linux GPU reached with Windows' own ssh. Standard library only.

Security: the app runs programs only from the engine folder the user chose (kept in the per-user settings file). SSH details
are checked and passed as separate arguments (never through a local shell); ssh uses the user's key (BatchMode: no password
is ever typed into or stored by the app). Model servers listen on 127.0.0.1 only; a cloud one is reached through an SSH tunnel
and needs a random key sent over the encrypted connection.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
BASE = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parents[1]
SOURCE = BASE / "engine-src" if FROZEN else BASE
SOURCE_PARTS = ("configs", "docs", "endless", "engine", "eval", "export", "prep", "probes", "runtime", "steer", "tt", "tune", "pyproject.toml", "LICENSE", "README.md", "Dockerfile.sandbox")
MIN_NEW = 200                                  # same as endless.update.MIN_NEW (that module needs numpy)
LOGS = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ThinkTrim"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*(/[A-Za-z0-9][A-Za-z0-9_.\-]*)?$")
EDITIONS = {
    "lite": "One constant nudge to the model. Runs in llama.cpp.",
    "baked-lite": "The nudge written into a copy of the weights (quick search).",
    "baked": "The nudge written into a copy of the weights (wider search).",
    "full-lite": "Nudges at paragraph breaks and stops thinking when the answer looks settled.",
    "full": "Like Full Lite, and sets the strength for each question.",
}


# ---------------- settings and hardware ----------------
def load_settings() -> dict:
    d = {"engine": str(LOGS / "engine"), "where": "local", "ssh": "", "key": "", "edition": "", "preset": "balanced",
         "endless": {"on": False, "start": "01:00", "end": "07:00", "idle": True}}
    try:
        d.update(json.loads((LOGS / "settings.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return d


def save_settings(s: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "settings.json").write_text(json.dumps(s, indent=1), encoding="utf-8")


def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def ram_gb() -> float:
    if os.name != "nt":
        return 0.0
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                    ("total", "free", "tp", "fp", "tv", "fv", "ev")]
    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total / 1e9


def on_ac_power() -> bool:
    if os.name != "nt":
        return True
    import ctypes

    class Power(ctypes.Structure):
        _fields_ = [(n, ctypes.c_byte) for n in ("ac", "battery", "percent", "flag")] + [("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
    p = Power()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
    return p.ac != 0


def hardware() -> dict:
    nv = _out(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if nv:
        name, mem = nv.splitlines()[0].rsplit(",", 1)
        return {"gpu": name.strip(), "nvidia_gb": float(mem) / 1024, "ram_gb": ram_gb()}
    names = _out(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"]) if os.name == "nt" else ""
    return {"gpu": ", ".join(names.splitlines()) or "none found", "nvidia_gb": 0.0, "ram_gb": ram_gb()}


def advice(model: str, hw: dict) -> str:
    """Rough fit from the size in the model's name (2 bytes per weight on an NVIDIA card, 4 on the processor)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-z])", Path(model).name)
    if not m:
        return "The model's size is not in its name, so the app cannot tell whether it fits."
    b = float(m.group(1))
    if hw["nvidia_gb"]:
        full, small, have = 2 * b + 2, 0.7 * b + 2, hw["nvidia_gb"]
        if full <= have:
            return f"Fits your NVIDIA card (needs about {full:.0f} GB of {have:.0f} GB)."
        if small <= have:
            return f"Fits your NVIDIA card only with the 4-bit option (about {small:.0f} GB of {have:.0f} GB). Baked needs full precision."
        return f"Too big for your NVIDIA card ({have:.0f} GB). Use a cloud GPU with about {full:.0f} GB."
    need = 4 * b + 2
    if need <= hw["ram_gb"]:
        return f"Runs on your processor (needs about {need:.0f} GB of {hw['ram_gb']:.0f} GB memory). Preparing is slow."
    return f"Needs about {need:.0f} GB of memory; this computer has {hw['ram_gb']:.0f} GB. Use a cloud GPU."


def edition_name(model: str, size: str, four_bit: bool, coding: bool = False) -> str:
    base = re.sub(r"[^A-Za-z0-9_.\-]+", "-", Path(model).name).strip("-.") or "model"
    return f"{base}-{size}" + ("-4bit" if four_bit else "") + ("-code" if coding else "")


def read_edition(folder) -> dict:
    return json.loads((Path(folder) / "edition.json").read_text(encoding="utf-8"))


def inside(folder, name: str) -> str:
    """A file named by edition.json (an edition may come from someone else): it must stay inside the edition folder."""
    p = Path(name)
    if not (p.drive or p.root or ".." in p.parts):
        root = Path(folder).resolve()
        full = (root / p).resolve()
        if full.is_relative_to(root) and full.is_file():
            return str(full)
    raise RuntimeError(f"This edition names a file that is missing or outside its folder: {name}")


# ---------------- ready-made packs (.ttpack): an edition as one file ----------------
PACK_TYPES = {".json", ".jsonl", ".md", ".txt", ".gguf", ".safetensors", ".model", ".jinja"}      # nothing that can run


def _plain_path(name: str) -> bool:
    p = Path(name)
    return bool(name) and not (p.drive or p.root or ".." in p.parts or ":" in name)


def export_pack(folder, target) -> Path:
    """One file with everything needed to use the edition elsewhere (and to continue Endless). Ratings are NOT included."""
    folder, target = Path(folder), Path(target)
    e = read_edition(folder)
    if e["revision"] == "local":
        raise RuntimeError("Only editions made from a Hugging Face model name can be saved as a pack.")
    specs = [s for s in e["presets"].values() if s]
    if not specs:
        raise RuntimeError("This edition has no preset to share.")
    work = (folder / e["work"]).resolve()
    files = {}
    for f in folder.rglob("*"):
        rel = f.relative_to(folder)
        if f.is_file() and rel.parts[0] not in ("work", "endless") and (f.suffix in PACK_TYPES or f.name == "LICENSE"):
            files[rel.as_posix()] = f
    for s in specs:                                          # a preset updated by Endless points into endless/
        for f in (folder / s["pack"]).glob("*"):
            files[f.relative_to(folder).as_posix()] = f
    for f in [work / "setup.json", *(work / "questions").glob("*")]:
        if f.is_file():
            files["work/" + f.relative_to(work).as_posix()] = f
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w") as z:
        for name, f in sorted(files.items()):
            if name != "edition.json":
                z.write(f, name, compress_type=zipfile.ZIP_STORED if f.suffix in (".gguf", ".safetensors") else zipfile.ZIP_DEFLATED)
        z.writestr("edition.json", json.dumps({**e, "work": "work"}, indent=1))
    part.replace(target)
    return target


def check_edition(folder: Path) -> None:
    """An edition from someone else: the fields the app and engine use must be what they claim to be."""
    bad = RuntimeError("This is not a valid ThinkTrim pack.")
    try:
        e = read_edition(folder)
        if e["format"] != 1 or e["edition"] not in EDITIONS or not MODEL_ID.match(e["model_id"]) or e["work"] != "work":
            raise bad
        if e.get("plain_gguf") and not _plain_path(e["plain_gguf"]):
            raise bad
        for s in e["presets"].values():
            if s is None:
                continue
            if not all(_plain_path(s[k]) for k in ("pack", "model", "gguf", "cvec") if k in s) or "pack" not in s:
                raise bad
            if "cvec" in s:
                float(s["scale"]), int(s["la"]), int(s["lb"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise bad from None


def import_pack(file, editions: Path) -> Path:
    file = Path(file)
    name = re.sub(r"[^A-Za-z0-9_.\-]+", "-", file.stem).strip("-.") or "pack"
    to, n = editions / "imported" / name, 1
    while to.exists():
        n += 1
        to = editions / "imported" / f"{name}-{n}"
    with zipfile.ZipFile(file) as z:
        for i in z.infolist():
            if not i.is_dir() and not (_plain_path(i.filename) and (Path(i.filename).suffix in PACK_TYPES or Path(i.filename).name == "LICENSE")):
                raise RuntimeError(f"The pack contains a file that does not belong in one: {i.filename}")
        editions.mkdir(parents=True, exist_ok=True)
        if sum(i.file_size for i in z.infolist()) > shutil.disk_usage(editions).free * 0.95:
            raise RuntimeError("There is not enough free disk space for this pack.")
        z.extractall(to)
    try:
        check_edition(to)
    except RuntimeError:
        shutil.rmtree(to, ignore_errors=True)
        raise
    return to


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
    else:
        os.kill(pid, 9)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(proc, url: str, seconds: int, log: Path) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if proc.poll() is not None:
            break
        try:
            if json.load(urllib.request.urlopen(url, timeout=3)).get("status") == "ok":
                return
        except Exception:
            time.sleep(1)
    if proc.poll() is None:
        kill_tree(proc.pid)
    raise RuntimeError(f"The model did not start. Details: {log}")


class Job:
    """A long local task whose output goes to a log file."""

    def __init__(self, cmd, log: Path, cwd=None, env=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = log
        with open(log, "w", encoding="utf-8") as f:                 # a fresh log: its last line says how THIS run ended
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)

    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        if self.running():
            kill_tree(self.proc.pid)

    def tail(self, n: int = 4000) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")[-n:] if self.log.exists() else ""


class Server:
    """A running model server: where to send questions."""

    def __init__(self, url: str, key: str | None, procs: list, plain_supported: bool):
        self.url, self.key, self.procs, self.plain_supported = url, key, procs, plain_supported

    def alive(self) -> bool:
        return all(p.poll() is None for p in self.procs)

    def close(self) -> None:
        for p in self.procs:
            if p.stdin:
                p.stdin.close()                 # tells a cloud server to stop
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if p.poll() is None:
                kill_tree(p.pid)


# ---------------- this computer ----------------
class Local:
    where = "local"

    def __init__(self, engine: str):
        self.dir = Path(engine)
        self.src, self.py = self.dir / "src", self.dir / "venv/Scripts/python.exe"

    def installed(self) -> bool:
        return (self.dir / "ready.txt").exists() and self.py.exists()

    def _env(self) -> dict:
        return {**os.environ, "THINKTRIM_HOME": str(self.src), "PYTHONUTF8": "1"}

    def _need(self) -> None:
        if not self.installed():
            raise RuntimeError("The engine is not set up yet. Open the Computer tab and press Set up.")

    def setup(self) -> Job:
        return Job(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SOURCE / "engine/setup_windows.ps1"),
                    "-Source", str(SOURCE), "-Engine", str(self.dir)], LOGS / "setup.log")

    def editions(self) -> Path:
        return self.dir / "editions"

    def prepare_args(self, model, edition, size, four_bit, coding=False) -> list[str]:
        if not (MODEL_ID.match(model) or Path(model).is_dir()):
            raise RuntimeError("Enter a Hugging Face model name such as Qwen/Qwen3-0.6B, or choose a model folder.")
        out = self.editions() / edition_name(model, size, four_bit, coding)
        return (["--model", model, "--edition", edition, "--size", size, "--out", str(out)]
                + (["--four-bit"] if four_bit else []) + (["--coding"] if coding else []))

    def estimate(self, *a) -> str:
        self._need()
        r = subprocess.run([str(self.py), "-m", "tune.prepare", *self.prepare_args(*a), "--dry-run"], cwd=self.src, env=self._env(),
                           capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW)
        return (r.stdout or r.stderr).strip()[-1500:]

    def prepare(self, *a) -> Job:
        self._need()
        return Job([str(self.py), "-u", "-m", "tune.prepare", *self.prepare_args(*a)],
                   LOGS / "prepare.log", cwd=self.src, env=self._env())

    def result(self, model, edition, size, four_bit, coding=False) -> Path:
        return self.editions() / edition_name(model, size, four_bit, coding) / edition

    def endless(self, folder: str, preset: str, log: Path) -> Job:
        self._need()
        return Job([str(self.py), "-u", "-m", "tune.endless_update", "--edition", folder, "--preset", preset, "--log", str(log)],
                   LOGS / "endless.log", cwd=self.src, env=self._env())

    def original(self, folder: str, preset: str) -> str:
        self._need()
        r = subprocess.run([str(self.py), "-m", "tune.endless_update", "--edition", folder, "--preset", preset, "--original"],
                           cwd=self.src, env=self._env(), capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW)
        return (r.stdout or r.stderr).strip()[-500:]

    def serve(self, folder: str, preset: str, bundled_llama: Path, plain: bool = False) -> Server:
        """llama.cpp when the edition has GGUF files, else the Python engine."""
        e = read_edition(folder)
        spec = e["presets"].get(preset)
        if spec is None:
            raise RuntimeError(f"This edition has no {preset} preset.")
        port, log = free_port(), LOGS / "server.log"
        LOGS.mkdir(parents=True, exist_ok=True)
        if "gguf" in spec:
            exe = self.dir / "llama/llama-server.exe"
            exe = exe if exe.exists() else bundled_llama
            gguf = e["plain_gguf"] if plain else spec["gguf"]
            if not gguf:
                raise RuntimeError("This edition has no unchanged model file to compare with.")
            # llama.cpp also loads DLLs from its working folder, so it never runs inside the edition folder: only in an
            # emptied per-user folder, which holds a copy of the control vector (its argument cannot contain "C:").
            run = LOGS / "run"
            shutil.rmtree(run, ignore_errors=True)
            run.mkdir(parents=True, exist_ok=True)
            cmd = [str(exe), "-m", inside(folder, gguf), "-c", "16384", "-np", "1", "-ngl", "99", "--jinja", "--reasoning-format", "deepseek",
                   "--host", "127.0.0.1", "--port", str(port)]
            if "cvec" in spec and not plain:
                shutil.copyfile(inside(folder, spec["cvec"]), run / "cvec.gguf")
                cmd += ["--control-vector-scaled", f"cvec.gguf:{float(spec['scale'])}",
                        "--control-vector-layer-range", str(int(spec["la"]) - 1), str(int(spec["lb"]) - 1)]
            with open(log, "w", encoding="utf-8") as f:
                p = subprocess.Popen(cmd, cwd=run, stdout=f, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
            wait_ready(p, f"http://127.0.0.1:{port}/health", 600, log)
            return Server(f"http://127.0.0.1:{port}", None, [p], False)
        if plain and "model" in spec:
            raise RuntimeError("This edition cannot show the unchanged model here.")
        self._need()
        key = secrets.token_urlsafe(24)
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([str(self.py), "-u", "-m", "tt.cli", "serve", "--edition", str(folder), "--preset", preset, "--port", str(port)],
                                 cwd=self.src, env={**self._env(), "THINKTRIM_API_KEY": key}, stdout=f, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        wait_ready(p, f"http://127.0.0.1:{port}/health", 1800, log)
        return Server(f"http://127.0.0.1:{port}", key, [p], "model" not in spec)


# ---------------- a rented Linux GPU ----------------
def parse_ssh(text: str) -> tuple[str, str, int]:
    """'user@host', 'user@host:port', or the command a provider shows: 'ssh -p 1234 user@host'. Extra options are ignored."""
    words = text.split()
    if words[:1] == ["ssh"]:
        words = words[1:]
    port, target, i = 22, "", 0
    while i < len(words):
        if words[i] == "-p" and i + 1 < len(words):
            port, i = int(words[i + 1]) if words[i + 1].isdigit() else 0, i + 2
        elif words[i] in ("-L", "-i", "-o", "-R"):
            i += 2
        elif words[i].startswith("-"):
            i += 1
        else:
            target, i = words[i], i + 1
    user, _, host = target.partition("@")
    if host.count(":") == 1:
        host, p = host.split(":")
        port = int(p) if p.isdigit() else 0
    if not (re.match(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$", user) and re.match(r"^[A-Za-z0-9][A-Za-z0-9.\-]*$", host) and 0 < port < 65536):
        raise RuntimeError("Paste the connection as  user@host  or  ssh -p PORT user@host")
    return user, host, port


class RemoteJob:
    def __init__(self, cloud: "Cloud", name: str):
        self.cloud, self.name = cloud, name

    def running(self) -> bool:
        return self.cloud.run(f"kill -0 $(cat ~/thinktrim/{self.name}.pid) 2>/dev/null && echo yes || echo no").strip().endswith("yes")

    def stop(self) -> None:
        self.cloud.run(f"kill -- -$(cat ~/thinktrim/{self.name}.pid) 2>/dev/null || true")

    def tail(self, n: int = 4000) -> str:
        return self.cloud.run(f"tail -c {int(n)} ~/thinktrim/{self.name}.log 2>/dev/null || true")


class Cloud:
    where = "cloud"

    def __init__(self, connection: str, key_file: str = ""):
        self.user, self.host, self.port = parse_ssh(connection)
        if key_file and not Path(key_file).is_file():
            raise RuntimeError("The key file was not found.")
        if not shutil.which("ssh"):
            raise RuntimeError("Windows' SSH client is missing: add 'OpenSSH Client' under Optional features.")
        self.key = key_file

    def ssh(self, *options: str) -> list[str]:
        base = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30", "-p", str(self.port)]
        if self.key:
            base += ["-i", self.key]
        return [*base, *options, f"{self.user}@{self.host}"]

    def run(self, command: str, stdin=None, timeout: int = 120) -> str:
        r = subprocess.run([*self.ssh(), command], stdin=stdin or subprocess.DEVNULL, capture_output=True, timeout=timeout, creationflags=NO_WINDOW)
        if r.returncode:
            raise RuntimeError("Cloud connection: " + r.stderr.decode(errors="replace").strip()[-500:])
        return r.stdout.decode(errors="replace")

    def _start(self, name: str, command: str) -> RemoteJob:
        self.run(f"cd ~/thinktrim || exit 1; setsid nohup bash -c {shlex.quote(command)} > {name}.log 2>&1 < /dev/null & echo $! > {name}.pid")
        return RemoteJob(self, name)

    def _upload(self, fill, command: str, timeout: int = 900) -> None:
        with tempfile.TemporaryFile() as f:
            fill(f)
            f.seek(0)
            self.run(command, stdin=f, timeout=timeout)

    def installed(self) -> bool:
        return self.run("test -f ~/thinktrim/ready.txt && echo yes || echo no").strip().endswith("yes")

    def setup(self) -> RemoteJob:
        def pack(f):
            with tarfile.open(fileobj=f, mode="w:gz") as t:
                for part in SOURCE_PARTS:
                    if (SOURCE / part).exists():
                        t.add(SOURCE / part, arcname=part, filter=lambda i: None if "__pycache__" in i.name else i)
        self._upload(pack, "mkdir -p ~/thinktrim/src && tar xzf - -C ~/thinktrim/src")
        self.run("sed -i 's/\\r$//' ~/thinktrim/src/engine/setup_linux.sh")
        return self._start("setup", "bash src/engine/setup_linux.sh")

    def _args(self, model, edition, size, four_bit, coding=False) -> str:
        if not MODEL_ID.match(model):
            raise RuntimeError("On a cloud GPU, enter a Hugging Face model name such as Qwen/Qwen3-8B.")
        a = ["--model", model, "--edition", edition, "--size", size, "--out", f"editions/{edition_name(model, size, four_bit, coding)}"]
        return shlex.join(a + (["--four-bit"] if four_bit else []) + (["--coding"] if coding else []))

    PY = 'THINKTRIM_HOME="$HOME/thinktrim/src" ../venv/bin/python -u'

    def _python(self, rest: str) -> str:
        return f"cd ~/thinktrim/src && {self.PY} {rest}"

    def _need(self) -> None:
        if not self.installed():
            raise RuntimeError("The engine is not set up on the cloud machine yet. Open the Computer tab and press Set up.")

    def estimate(self, *a) -> str:
        self._need()
        return self.run(self._python(f"-m tune.prepare {self._args(*a)} --dry-run"), timeout=300).strip()[-1500:]

    def prepare(self, *a) -> RemoteJob:
        self._need()
        return self._start("prepare", f'cd src && {self.PY} -m tune.prepare {self._args(*a)}')

    def result(self, model, edition, size, four_bit, coding=False) -> str:
        return f"cloud:{edition_name(model, size, four_bit, coding)}/{edition}"

    @staticmethod
    def _folder(folder: str) -> str:
        rel = folder.removeprefix("cloud:")
        if not re.match(r"^[A-Za-z0-9_.\-]+/[a-z\-]+$", rel) or ".." in rel:
            raise RuntimeError("Not a cloud edition.")
        return f"editions/{rel}"

    def read_edition(self, folder: str) -> dict:
        return json.loads(self.run(f"cat ~/thinktrim/src/{self._folder(folder)}/edition.json"))

    def endless(self, folder: str, preset: str, log: Path) -> RemoteJob:
        self._need()
        rel = self._folder(folder)
        self._upload(lambda f: f.write(log.read_bytes()), f"cat > ~/thinktrim/src/{rel}/endless.sqlite")
        return self._start("endless", f"cd src && {self.PY} -m tune.endless_update --edition {rel} --preset {shlex.quote(preset)} --log {rel}/endless.sqlite")

    def original(self, folder: str, preset: str) -> str:
        return self.run(self._python(f"-m tune.endless_update --edition {self._folder(folder)} --preset {shlex.quote(preset)} --original")).strip()

    def serve(self, folder: str, preset: str, bundled_llama: Path = None, plain: bool = False) -> Server:
        """The Python engine on the cloud machine, reached through a tunnel. It stops when the connection closes."""
        self._need()
        rel = self._folder(folder)
        spec = self.read_edition(folder)["presets"].get(preset)
        if spec is None:
            raise RuntimeError(f"This edition has no {preset} preset.")
        if plain and "model" in spec:
            raise RuntimeError("This edition cannot show the unchanged model here.")
        local, remote, key, log = free_port(), 20000 + secrets.randbelow(20000), secrets.token_urlsafe(24), LOGS / "server.log"
        script = (f"cd ~/thinktrim/src && read -r THINKTRIM_API_KEY && export THINKTRIM_API_KEY && {{ {self.PY} -m tt.cli serve --edition {rel} "
                  f"--preset {shlex.quote(preset)} --port {remote} < /dev/null & P=$!; cat > /dev/null; kill $P; }}")
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([*self.ssh("-L", f"{local}:127.0.0.1:{remote}", "-o", "ExitOnForwardFailure=yes"), script],
                                 stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        p.stdin.write((key + "\n").encode())
        p.stdin.flush()
        wait_ready(p, f"http://127.0.0.1:{local}/health", 1800, log)
        return Server(f"http://127.0.0.1:{local}", key, [p], "model" not in spec)

    def download(self, folder: str, to: Path) -> Path:
        """Copy a prepared edition to this computer (for the llama.cpp editions, or to keep it before deleting the machine)."""
        rel = self._folder(folder)
        to = to / folder.removeprefix("cloud:")
        to.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile() as f:
            r = subprocess.run([*self.ssh(), f"tar czf - -C ~/thinktrim/src/{rel} ."], stdout=f, stderr=subprocess.PIPE, timeout=7200, creationflags=NO_WINDOW)
            if r.returncode:
                raise RuntimeError("Download failed: " + r.stderr.decode(errors="replace")[-500:])
            f.seek(0)
            with tarfile.open(fileobj=f, mode="r:gz") as t:
                t.extractall(to, filter="data")             # refuses paths that leave the folder
        return to


def runner(settings: dict):
    return Cloud(settings["ssh"], settings["key"]) if settings["where"] == "cloud" else Local(settings["engine"])


def ask(server: Server, question: str, thinking: bool, plain: bool, stop_flag, on_update, coding: bool = False) -> dict:
    """One question over the OpenAI-style chat API. on_update(thinking, answer, tokens)."""
    how = ("Write a complete Python 3 solution. Put the final program in a single ```python code block." if coding
           else "Please reason step by step, and put your final answer within \\boxed{}.")
    body = {"messages": [{"role": "user", "content": question.strip() + "\n\n" + how}],
            "max_tokens": 8192, "temperature": 0.6, "stream": True, "chat_template_kwargs": {"enable_thinking": thinking}, "plain": plain}
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {server.key}"} if server.key else {})}
    req = urllib.request.Request(server.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    think, answer, tokens, n_think, t0, stopped = "", "", 0, 0, time.time(), False
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if stop_flag.is_set():
                stopped = True
                break
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0].get("delta", {})
            a, b = delta.get("reasoning_content") or "", delta.get("content") or ""
            if a or b:
                think, answer, tokens, n_think = think + a, answer + b, tokens + 1, n_think + bool(a)
                on_update(think, answer, tokens)
    return {"thinking": think.strip(), "answer": answer.strip(), "think_tokens": n_think, "seconds": time.time() - t0, "stopped": stopped, "cut": False}
