"""ThinkTrim desktop app: black and white, for non-coders. Standard library only, so it packages into a small program.

"Ask": the built-in model (Qwen3-0.6B, run by llama.cpp) with full, limited or no thinking, or a prepared edition.
"Computer" / "Prepare" / "Endless": set up the engine here or on a cloud GPU, prepare editions, keep adjusting them
(edition_pages.py, engines.py). "Experiment" (developer only): the Lite test run.

  python app/thinktrim_app.py                 run
  python app/thinktrim_app.py --selftest F    ask one question in all three modes, write the result to file F, exit
"""
from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.request
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

from edition_pages import EditionPages  # noqa: E402
from widgets import BG, BIG, FG, FONT, MUTED, SMALL, button, label, menu, put, radio, textbox  # noqa: E402

FROZEN = getattr(sys, "frozen", False)
BASE = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parents[1]


def developer_folder(argv, env, frozen: bool, base: Path):
    """Where the experiment's scripts and Python live. The app EXECUTES files from there, so the packaged program never guesses a
    path (anyone could create a folder at a guessable place): it is used only if named by `--home DIR` or THINKTRIM_HOME."""
    if "--home" in argv[1:-1]:
        return Path(argv[argv.index("--home") + 1])
    if env.get("THINKTRIM_HOME"):
        return Path(env["THINKTRIM_HOME"])
    return None if frozen else base


REPO = developer_folder(sys.argv, os.environ, FROZEN, BASE)
LLAMA = BASE / ("llama" if FROZEN else ".tools/llama-bin") / "llama-server.exe"
MODEL = BASE / ("model" if FROZEN else ".tools/demo-work") / "qwen3-0.6b-q8_0.gguf"
LOGS = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ThinkTrim"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

CONTEXT, THINK_FULL, ANSWER = 8192, 4096, 1024
LIMITS = {"Short (256)": 256, "Medium (768)": 768, "Long (1536)": 1536}
MODES = {"full": "Full thinking", "limited": "Limited thinking", "off": "No thinking"}
LABELS = {**MODES, "edition": "Edition", "plain": "Unchanged model"}
EXAMPLES = ["What is 17 x 23?", "A train goes 120 km in 1.5 hours. What is its speed?", "If 3x + 7 = 31, what is x?"]
# experiment progress: file -> expected number of saved answers (the approved reduced run)
TARGETS = [("Collecting example answers", "llama/direction_traces.jsonl", 72), ("Choosing the weight edit", "llama/selection.jsonl", 48),
           ("Testing the weight edit", "llama/test.jsonl", 90), ("Timing", "llama/latency.jsonl", 24),
           ("Training the stop detector", "hf/settled_answers.jsonl", 0), ("Choosing the steering", "hf/selection.jsonl", 60),
           ("Testing the steering", "hf/test.jsonl", 120), ("Timing the steering", "hf/latency.jsonl", 30)]


# ---------------- model ----------------
def prompt_for(question: str, thinking: bool) -> str:
    """Qwen3 chat format; the math instruction is the model card's wording."""
    q = question.strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    head = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    return head + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")


def split_thinking(text: str) -> tuple[str, str, bool]:
    """(thinking, answer, thinking finished)."""
    if "</think>" in text:
        t, a = text.split("</think>", 1)
        return t.strip(), a.strip(), True
    return text.strip(), "", False


class Engine:
    """One llama.cpp server on this computer only."""

    def __init__(self):
        self.proc, self.port, self.stop_flag, self._log = None, None, threading.Event(), None

    def start(self) -> None:
        if self.proc and self.proc.poll() is None:
            return
        for p, what in ((LLAMA, "the llama.cpp program"), (MODEL, "the AI model file")):
            if not p.exists():
                raise RuntimeError(f"Missing {what}: {p}")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        LOGS.mkdir(parents=True, exist_ok=True)
        self._log = open(LOGS / "engine.log", "w", encoding="utf-8")                # a file, never an unread pipe
        threads = max(2, (os.cpu_count() or 4) - 2)
        self.proc = subprocess.Popen([str(LLAMA), "-m", str(MODEL), "-c", str(CONTEXT), "-np", "1", "--host", "127.0.0.1", "--port", str(self.port),
                                      "--threads", str(threads)], stdout=self._log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        end = time.time() + 180
        while time.time() < end:
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)).get("status") == "ok":
                    return
            except Exception:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.5)
        raise RuntimeError(f"The AI model could not start. Details: {LOGS / 'engine.log'}")

    def stream(self, prompt: str, n: int, stop: list[str], on_text) -> tuple[str, int, str]:
        """Returns (text, tokens, why it ended: 'word', 'limit', 'eos' or 'stopped')."""
        body = {"prompt": prompt, "n_predict": n, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": True,
                "stop": stop + ["<|im_end|>"], "cache_prompt": False}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        text, tokens, why = "", 0, "eos"
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if self.stop_flag.is_set():
                    return text, tokens, "stopped"
                if not line.startswith(b"data: "):
                    continue
                d = json.loads(line[6:])
                if d.get("stop"):
                    why = d.get("stop_type", "eos")
                    if why == "word" and d.get("stopping_word") == "<|im_end|>":
                        why = "eos"
                    tokens = d.get("tokens_predicted", tokens)
                    break
                text += d.get("content", "")
                tokens += 1
                on_text(text, tokens)
        return text, tokens, why

    def ask(self, question: str, mode: str, limit: int, on_update) -> dict:
        """mode: full | limited | off. on_update(thinking, answer, tokens so far)."""
        self.stop_flag.clear()
        t0 = time.time()
        if mode == "off":
            ans, n, why = self.stream(prompt_for(question, False), ANSWER, [], lambda t, k: on_update("", t, k))
            return {"thinking": "", "answer": ans.strip(), "think_tokens": 0, "seconds": time.time() - t0, "stopped": why == "stopped", "cut": why == "limit"}
        p, cap = prompt_for(question, True), THINK_FULL if mode == "full" else limit
        think, n, why = self.stream(p, cap, ["</think>"], lambda t, k: on_update(t, "", k))
        answer, cut = "", False
        if why != "stopped" and (why != "eos"):
            if why == "limit" and mode == "full":
                cut = True                                             # ran out of room while still thinking: no answer
            else:                                                      # thinking finished, or the chosen limit was reached
                answer, _, why2 = self.stream(p + think + "\n</think>\n\n", ANSWER, [], lambda t, k: on_update(think, t, n))
                why, cut = why2, why2 == "limit"
        return {"thinking": think.strip(), "answer": answer.strip(), "think_tokens": n, "seconds": time.time() - t0, "stopped": why == "stopped", "cut": cut}

    def close(self):
        self.stop_flag.set()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if self._log:
            self._log.close()


# ---------------- experiment (developer files) ----------------
def experiment_available() -> bool:
    return REPO is not None and (REPO / ".venv/Scripts/python.exe").exists() and (REPO / "scripts/lite_cpu.py").exists()


def experiment_progress(data: Path) -> list[tuple[str, int, int]]:
    out = []
    for name, f, target in TARGETS:
        p = data / f
        n = sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0
        out.append((name, n, target))
    return out


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)


# ---------------- window ----------------
class App(EditionPages):
    def __init__(self, root: tk.Tk):
        self.root, self.engine, self.events = root, Engine(), queue.Queue()
        self.busy, self.run_proc, self.history = False, None, []
        root.title("ThinkTrim")
        root.configure(bg=BG)
        k = root.winfo_fpixels("1i") / 96                                   # display scaling (1.0 at 100%, 1.5 at 150%)
        w, h = min(int(900 * k), root.winfo_screenwidth() - 60), min(int(900 * k), root.winfo_screenheight() - 110)
        root.geometry(f"{w}x{h}+30+10")
        root.minsize(min(int(700 * k), w), min(int(640 * k), h))
        root.protocol("WM_DELETE_WINDOW", self.close)
        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=24, pady=(18, 6))
        label(head, "ThinkTrim", BIG).pack(side="left")
        self.tabs = tk.Frame(head, bg=BG)
        self.tabs.pack(side="right")
        tk.Frame(root, bg=FG, height=2).pack(fill="x", padx=24)
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True, padx=24, pady=12)
        self.pages, self.tab_buttons = {}, {}
        self.init_editions()
        self.add_page("Ask", self.build_ask)
        self.add_page("Computer", self.build_computer)
        self.add_page("Prepare", self.build_prepare)
        self.add_page("Endless", self.build_endless)
        if experiment_available():
            self.add_page("Experiment", self.build_experiment)
        self.add_page("About", self.build_about)
        self.show("Ask")
        self.root.after(100, self.pump)

    def add_page(self, name, build):
        page = tk.Frame(self.body, bg=BG)
        build(page)
        self.pages[name] = page
        b = button(self.tabs, name, lambda: self.show(name))
        b.pack(side="left", padx=(6, 0))
        self.tab_buttons[name] = b

    def show(self, name):
        for n, p in self.pages.items():
            p.pack_forget()
            self.tab_buttons[n].config(bg=FG if n == name else BG, fg=BG if n == name else FG)
        self.pages[name].pack(fill="both", expand=True)

    # ---- ask ----
    def build_ask(self, page):
        label(page, "Type a question and press Ask.").pack(fill="x")
        qf, self.question = textbox(page, 3, readonly=False)
        qf.pack(fill="x", pady=(6, 4))
        self.question.insert("1.0", EXAMPLES[0])
        ex = tk.Frame(page, bg=BG)
        ex.pack(fill="x")
        label(ex, "Examples:", SMALL, MUTED).pack(side="left")
        for i, e in enumerate(EXAMPLES, 1):
            button(ex, f"Example {i}", lambda e=e: (self.question.delete("1.0", "end"), self.question.insert("1.0", e))).pack(side="left", padx=(6, 0))
        pick = tk.Frame(page, bg=BG)
        pick.pack(fill="x", pady=(10, 0))
        label(pick, "Answer with:").pack(side="left")
        self.source = tk.StringVar(value="builtin")
        radio(pick, "Built-in Qwen3-0.6B", self.source, "builtin", self.source_changed).pack(side="left", padx=(10, 0))
        radio(pick, "A prepared edition", self.source, "edition", self.source_changed).pack(side="left", padx=(10, 0))
        options = tk.Frame(page, bg=BG)
        options.pack(fill="x")
        self.builtin_options, self.edition_options = tk.Frame(options, bg=BG), tk.Frame(options, bg=BG)
        row = tk.Frame(self.builtin_options, bg=BG)
        row.pack(fill="x", pady=(8, 0))
        label(row, "How much may it think?").pack(side="left")
        self.mode = tk.StringVar(value="full")
        for key, text in MODES.items():
            tk.Radiobutton(row, text=text, value=key, variable=self.mode, font=FONT, bg=BG, fg=FG, activebackground=BG, selectcolor=BG, highlightthickness=0).pack(side="left", padx=(10, 0))
        self.limit = tk.StringVar(value="Medium (768)")
        menu(row, self.limit, LIMITS).pack(side="left", padx=(8, 0))
        go = tk.Frame(page, bg=BG)
        go.pack(fill="x", pady=(10, 0))
        self.ask_b = button(go, "Ask", lambda: self.start([self.mode.get()] if self.source.get() == "builtin" else ["edition"]), primary=True)
        self.ask_b.pack(side="left")
        self.compare_b = button(go, "Compare all three", lambda: self.start(list(MODES) if self.source.get() == "builtin" else ["edition", "plain"]))
        self.compare_b.pack(side="left", padx=(8, 0))
        self.stop_b = button(go, "Stop", lambda: self.engine.stop_flag.set())
        self.stop_b.pack(side="left", padx=(8, 0))
        self.stop_b.config(state="disabled")
        self.status = label(go, "Ready.", SMALL, MUTED)
        self.status.pack(side="left", padx=(12, 0))
        # the bottom parts are packed first, so a small window shrinks the two text areas instead of cutting these off
        label(page, "The built-in model is very small and can make mistakes.", SMALL, MUTED).pack(side="bottom", fill="x", pady=(6, 0))
        cf, self.table = textbox(page, 4)
        self.table.config(font=("Consolas", 10), wrap="none")
        cf.pack(side="bottom", fill="x")
        label(page, "Comparison", ("Segoe UI", 10, "bold")).pack(side="bottom", fill="x", pady=(8, 2))
        put(self.table, "Each answer you get is listed here with its time and thinking length.")
        label(page, "Thinking", ("Segoe UI", 10, "bold")).pack(fill="x", pady=(10, 2))
        tf, self.thinking = textbox(page, 2, MUTED)
        tf.pack(fill="both", expand=True)
        label(page, "Answer", ("Segoe UI", 10, "bold")).pack(fill="x", pady=(8, 2))
        af, self.answer = textbox(page, 2)
        af.pack(fill="both", expand=True)
        self.build_edition_rows(self.edition_options)
        self.source_changed()

    def source_changed(self):
        builtin = self.source.get() == "builtin"
        (self.edition_options if builtin else self.builtin_options).pack_forget()
        (self.builtin_options if builtin else self.edition_options).pack(fill="x")
        self.compare_b.config(text="Compare all three" if builtin else "Compare with unchanged model")
        if builtin:
            self.close_server()
        else:
            self.engine.close()

    def bundled_llama(self) -> Path:
        return LLAMA

    def start(self, modes):
        q = self.question.get("1.0", "end").strip()
        if self.busy or not q:
            return
        if self.run_proc and self.run_proc.poll() is None:
            self.status.config(text="The experiment is running. Pause it first (Experiment tab).")
            return
        if any(j and getattr(j, "proc", None) and j.running() for j in (self.job, self.endless_job)):
            self.status.config(text="Preparing or Endless is running. Pause it first.")
            return
        edition = None
        if self.source.get() == "edition":
            if not self.settings["edition"]:
                self.status.config(text="Choose an edition first (Open folder, or prepare one).")
                return
            edition = (self.settings["edition"], self.preset.get(), bool(self.coding_question.get()))
        self.busy = True
        self.ask_b.config(state="disabled")
        self.compare_b.config(state="disabled")
        self.stop_b.config(state="normal")
        threading.Thread(target=self.work, args=(q, modes, LIMITS[self.limit.get()], edition), daemon=True).start()

    def work(self, q, modes, limit, edition=None):
        try:
            if edition:
                return self.ask_edition(q, modes, *edition)
            self.events.put(("status", "Starting the AI (first time takes a moment)..."))
            self.engine.start()
            for m in modes:
                self.events.put(("clear", None))
                last = [0.0]

                def update(think, ans, n, m=m):
                    if time.time() - last[0] > 0.15:
                        last[0] = time.time()
                        self.events.put(("live", (think, ans, f"{MODES[m]}: writing... {n} thinking tokens" if not ans else f"{MODES[m]}: writing the answer...")))
                r = self.engine.ask(q, m, limit, update)
                self.events.put(("done", (q, m, r)))
                if r["stopped"]:
                    break
        except Exception as e:
            self.events.put(("status", f"Something went wrong: {e}"))
        finally:
            self.events.put(("idle", None))

    def finished(self, q, mode, r):
        note = " (stopped)" if r["stopped"] else " (ran out of room)" if r["cut"] else ""
        put(self.thinking, r["thinking"] or "(no thinking)")
        put(self.answer, r["answer"] or "(no answer" + note + ")")
        self.status.config(text=f"{LABELS[mode]}: {r['seconds']:.1f} s, {r['think_tokens']} thinking tokens{note}")
        short = " ".join(r["answer"].replace("$", "").split())[-34:] or "-"
        self.history.insert(0, f"{LABELS[mode]:17s}{r['seconds']:6.1f} s {r['think_tokens']:5d}   ...{short}{note}")
        put(self.table, "mode               time  tokens  end of the answer (newest first)\n" + "\n".join(self.history))
        self.table.see("1.0")
        self.answered(q, mode, r)

    # ---- experiment ----
    def build_experiment(self, page):
        label(page, "The ThinkTrim test run on the small model. It takes many hours and uses the whole computer.\nKeep the charger plugged in and the lid open. Pausing keeps everything done so far.").pack(fill="x")
        row = tk.Frame(page, bg=BG)
        row.pack(fill="x", pady=(10, 8))
        self.run_b = button(row, "Start / continue", self.run_start, primary=True)
        self.run_b.pack(side="left")
        self.pause_b = button(row, "Pause", self.run_pause)
        self.pause_b.pack(side="left", padx=(8, 0))
        button(row, "Open results folder", lambda: os.startfile(REPO / "reports")).pack(side="left", padx=(8, 0))
        self.run_status = label(row, "Paused.", SMALL, MUTED)
        self.run_status.pack(side="left", padx=(12, 0))
        pf, self.progress = textbox(page, 10)
        self.progress.config(font=("Consolas", 10), wrap="none")
        pf.pack(fill="x")
        label(page, "Results", ("Segoe UI", 10, "bold")).pack(fill="x", pady=(10, 2))
        rf, self.results = textbox(page, 12)
        rf.pack(fill="both", expand=True)
        self.refresh_experiment()

    def run_start(self):
        if self.run_proc and self.run_proc.poll() is None:
            return
        if self.busy:
            self.run_status.config(text="Wait for the question on the Ask tab to finish.")
            return
        self.engine.close()
        self.engine = Engine()
        log = REPO / "data/lite_cpu/run.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self.run_proc = subprocess.Popen([str(REPO / ".venv/Scripts/python.exe"), "-u", str(REPO / "scripts/lite_cpu.py"), "run"], cwd=REPO,
                                         stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT, creationflags=NO_WINDOW)

    def run_pause(self):
        if self.run_proc and self.run_proc.poll() is None:
            kill_tree(self.run_proc.pid)
            self.run_proc.wait(timeout=30)
        self.run_proc = None

    def refresh_experiment(self):
        running = bool(self.run_proc and self.run_proc.poll() is None)
        data = REPO / "data/lite_cpu"
        lines = []
        for name, n, target in experiment_progress(data):
            if target:
                k = int(24 * min(n / target, 1))
                lines.append(f"{name:28s} [{'#' * k}{'.' * (24 - k)}] {n:3d} / {target}")
            else:
                lines.append(f"{name:28s} {n} saved")
        put(self.progress, "\n".join(lines))
        if running:
            stage = (data / "stage.txt").read_text(encoding="utf-8") if (data / "stage.txt").exists() else "starting"
            self.run_status.config(text="Running: " + stage)
        elif self.run_proc is not None and self.run_proc.poll() != 0:
            self.run_status.config(text="Stopped with a problem. See data\\lite_cpu\\run.log")
        else:
            self.run_status.config(text="Finished." if self.run_proc is not None else "Paused.")
        self.run_b.config(state="disabled" if running else "normal")
        self.pause_b.config(state="normal" if running else "disabled")
        report = REPO / "reports/lite_cpu_report.md"
        text = report.read_text(encoding="utf-8") if report.exists() else "No results yet. They appear here when the first part of the run finishes."
        if getattr(self, "_report", None) != text:
            self._report = text
            put(self.results, text)
            self.results.see("1.0")
        self.root.after(3000, self.refresh_experiment)

    # ---- about ----
    def build_about(self, page):
        text = ("What is this?\n"
                "Some AI models write a long 'thinking' section before answering. ThinkTrim changes how a model thinks, with the aim of "
                "making that section shorter.\n\n"
                "Editions\n"
                "Lite: one constant nudge.\n"
                "Baked Lite and Baked: the nudge written into a copy of the model's weights.\n"
                "Full Lite: nudges at paragraph breaks and stops thinking when the answer looks settled.\n"
                "Full: like Full Lite, and sets the strength for each question.\n"
                "Each prepared edition has Safe, Balanced and Fast presets and a report card.\n\n"
                "How to use it\n"
                "The built-in model works right away. For editions: set up the engine (Computer), prepare an edition (Prepare), then ask (Ask). "
                "Endless keeps adjusting an edition from your ratings.\n\n"
                "Privacy\n"
                "On this computer, your questions stay here. With a cloud GPU they are sent to the machine you rented.\n\n"
                "Licences\n"
                "ThinkTrim: MIT License. Built-in model: Qwen3-0.6B (Apache License 2.0). Engine: llama.cpp (MIT License).")
        f, t = textbox(page, 20)
        f.pack(fill="both", expand=True)
        put(t, text)
        t.see("1.0")

    # ---- plumbing ----
    def pump(self):
        try:
            while True:
                kind, v = self.events.get_nowait()
                if kind == "status":
                    self.status.config(text=v)
                elif kind == "clear":
                    put(self.thinking, "")
                    put(self.answer, "")
                elif kind == "live":
                    put(self.thinking, v[0])
                    put(self.answer, v[1])
                    self.status.config(text=v[2])
                elif kind == "call":
                    v()
                elif kind == "done":
                    self.finished(*v)
                elif kind == "idle":
                    self.busy = False
                    self.ask_b.config(state="normal")
                    self.compare_b.config(state="normal")
                    self.stop_b.config(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self.pump)

    def close(self):
        from tkinter import messagebox
        if self.run_proc and self.run_proc.poll() is None:
            if not messagebox.askokcancel("ThinkTrim", "The experiment is running. Closing will pause it. Close?"):
                return
            self.run_pause()
        local = [j for j in (self.job, self.endless_job) if j and getattr(j, "proc", None) and j.running()]
        if local:
            if not messagebox.askokcancel("ThinkTrim", "Preparing is running. Closing will pause it. Close?"):
                return
            for j in local:
                j.stop()
        self.close_server()
        self.engine.close()
        self.root.destroy()


def selftest(out: str) -> int:
    e, res = Engine(), {}
    try:
        e.start()
        for m in MODES:
            r = e.ask("What is 17 x 23?", m, 256, lambda *a: None)
            res[m] = {k: r[k] for k in ("answer", "think_tokens", "seconds", "cut")}
        ok = all(r["answer"] for r in res.values())
    except Exception as ex:
        res["error"], ok = str(ex), False
    finally:
        e.close()
    Path(out).write_text(json.dumps({"ok": ok, **res}, indent=1), encoding="utf-8")
    return 0 if ok else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest(sys.argv[sys.argv.index("--selftest") + 1])
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)          # sharp text on high-resolution screens
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
