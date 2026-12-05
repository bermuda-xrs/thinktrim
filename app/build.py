"""Build the Windows app: dist/ThinkTrim/ (portable) with ThinkTrim.exe, llama.cpp, the model and the licences, and
dist/ThinkTrim-Setup.exe (installer, when NSIS is under .tools/nsis). Ready-made packs placed in packs/ are included.
  .venv\\Scripts\\python app\\build.py        (needs pyinstaller, the llama.cpp download and the converted model under .tools/)
Not for publishing without the owner's approval (D7)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/ThinkTrim"
VERSION = "0.0.1"
README = """ThinkTrim
=========
Double-click ThinkTrim.exe. Type a question and press Ask. "Compare all three" shows full, limited and no thinking side by side.
Editions: set up the engine on the Computer tab (needs Python 3.11+ for this computer), then use the Prepare tab.
The first question takes a few seconds longer while the AI starts. Closing the window stops everything.

Keep all files in this folder together. To move the app to another Windows computer, copy the whole folder (about 1 GB).
If Windows warns about an unknown publisher: the program is not code-signed.

The built-in model is very small and can make mistakes.
Licences: LICENSE-ThinkTrim.txt, LICENSE-llama.cpp.txt, LICENSE-Qwen3-0.6B.txt.
"""


def copy_engine_source(to: Path) -> None:
    """What the app installs on this computer or copies to a cloud machine when the user presses Set up."""
    sys.path.insert(0, str(ROOT / "app"))
    from engines import SOURCE_PARTS
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    for part in SOURCE_PARTS:
        src = ROOT / part
        if src.is_dir():
            shutil.copytree(src, to / part, ignore=shutil.ignore_patterns("__pycache__", "upstream_9b"))
        else:
            shutil.copy2(src, to / part)


def main() -> int:
    llama, model = ROOT / ".tools/llama-bin", ROOT / ".tools/demo-work/qwen3-0.6b-q8_0.gguf"
    src = next((ROOT / ".tools/llama-src").glob("llama.cpp-*"), None)
    for p in (llama / "llama-server.exe", model):
        if not p.exists():
            sys.exit(f"missing {p}")
    work = ROOT / "build/app"
    r = subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onedir", "--name", "ThinkTrim",
                        "--distpath", str(ROOT / "dist"), "--workpath", str(work), "--specpath", str(work),
                        "--paths", str(ROOT), "--paths", str(ROOT / "app"), str(ROOT / "app/thinktrim_app.py")], cwd=ROOT)
    if r.returncode:
        return r.returncode
    shutil.copytree(llama, OUT / "llama", ignore=shutil.ignore_patterns("*.zip"), dirs_exist_ok=True)
    (OUT / "model").mkdir(exist_ok=True)
    shutil.copy2(model, OUT / "model" / model.name)
    lic = src / "LICENSE" if src and (src / "LICENSE").exists() else None
    if lic is None:
        (OUT / "LICENSE-llama.cpp.txt").write_bytes(urllib.request.urlopen("https://raw.githubusercontent.com/ggml-org/llama.cpp/b12843/LICENSE", timeout=60).read())
    else:
        shutil.copy2(lic, OUT / "LICENSE-llama.cpp.txt")
    q = ROOT / ".tools/qwen3-0.6b/LICENSE"
    if not q.exists():
        q.write_bytes(urllib.request.urlopen("https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/LICENSE", timeout=60).read())
    shutil.copy2(q, OUT / "LICENSE-Qwen3-0.6B.txt")
    copy_engine_source(OUT / "engine-src")
    shutil.copy2(ROOT / "LICENSE", OUT / "LICENSE-ThinkTrim.txt")
    (OUT / "README.txt").write_text(README, encoding="utf-8")
    shutil.rmtree(OUT / "packs", ignore_errors=True)
    packs = sorted((ROOT / "packs").glob("*.ttpack"))
    if packs:
        (OUT / "packs").mkdir()
        for p in packs:
            shutil.copy2(p, OUT / "packs" / p.name)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9
    print(f"built {OUT} ({size:.2f} GB, {len(packs)} ready-made packs)")
    return installer()


def installer() -> int:
    makensis = next((ROOT / ".tools/nsis").glob("nsis-*/makensis.exe"), None)
    if makensis is None:
        print("NSIS not found under .tools/nsis: no installer built")
        return 0
    out = ROOT / "dist/ThinkTrim-Setup.exe"
    r = subprocess.run([str(makensis), "/V2", f"/DSOURCE={OUT}", f"/DOUTFILE={out}", f"/DVERSION={VERSION}", str(ROOT / "app/installer.nsi")], cwd=ROOT)
    if r.returncode == 0:
        print(f"built {out} ({out.stat().st_size / 1e9:.2f} GB)")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
