"""The edition pages: where things run (Computer), preparing an edition (Prepare), Endless, and using an edition on Ask.
Mixed into thinktrim_app.App. Slow work (setup, ssh, model servers) runs in threads and reports back through self.events."""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import engines
from endless import logstore, scheduler
from widgets import BG, BOLD, FG, MUTED, SMALL, button, check, entry, label, menu, put, radio, row, textbox

PRESETS = ("safe", "balanced", "fast")


class EditionPages:
    def init_editions(self):
        self.settings = engines.load_settings()
        self.server, self.server_key, self.job, self.endless_job = None, None, None, None
        self.last_request, self.last_answer, self.endless_tried, self.prepared = None, None, 0, None

    def background(self, work, done=None, status=None):
        """Run work() in a thread; done(result) runs back on the window's thread."""
        say = (status or self.status).config

        def run():
            try:
                result = work()
                if done:
                    self.events.put(("call", lambda: done(result)))
            except Exception as e:
                msg = f"Problem: {e}"
                self.events.put(("call", lambda: (say(text=msg[:140]), messagebox.showerror("ThinkTrim", msg))))
        threading.Thread(target=run, daemon=True).start()

    def remember(self, **values):
        self.settings.update(values)
        engines.save_settings(self.settings)

    def runner(self):
        return engines.runner(self.settings)

    # ---------------- using an edition (rows on the Ask page) ----------------
    def build_edition_rows(self, parent):
        top = row(parent, (8, 0))
        label(top, "Edition:").pack(side="left")
        self.edition_label = label(top, "", SMALL, MUTED)
        button(top, "Open folder...", self.choose_edition).pack(side="left", padx=(8, 0))
        self.preset = tk.StringVar(value=self.settings["preset"])
        menu(top, self.preset, PRESETS, command=lambda _: self.edition_changed()).pack(side="left", padx=(8, 0))
        button(top, "Report card", self.show_card).pack(side="left", padx=(8, 0))
        self.edition_label.pack(side="left", padx=(10, 0))
        packs = row(parent, (6, 0))
        label(packs, "Ready-made packs:", SMALL).pack(side="left")
        button(packs, "Load a pack...", self.load_pack).pack(side="left", padx=(8, 0))
        button(packs, "Save this edition as a pack...", self.save_pack).pack(side="left", padx=(8, 0))
        self.coding_question = tk.BooleanVar(value=False)
        check(packs, "coding question", self.coding_question).pack(side="left", padx=(12, 0))
        self.rate_row = row(parent, (6, 0))
        self.right, self.length = tk.StringVar(value="yes"), tk.StringVar(value="fine")
        label(self.rate_row, "Endless: right?", SMALL).pack(side="left")
        for v in ("yes", "no"):
            radio(self.rate_row, v, self.right, v).pack(side="left")
        label(self.rate_row, "thinking was", SMALL).pack(side="left", padx=(10, 0))
        for v in ("too short", "fine", "too long"):
            radio(self.rate_row, v, self.length, v).pack(side="left")
        self.rate_b = button(self.rate_row, "Save rating", self.save_rating)
        self.rate_b.pack(side="left", padx=(8, 0))
        self.rate_b.config(state="disabled")
        self.edition_changed()

    def choose_edition(self):
        if self.settings["where"] == "cloud":
            return messagebox.showinfo("ThinkTrim", "For a cloud edition, prepare it on the Prepare tab and press 'Use this edition'.")
        d = filedialog.askdirectory(title="Choose an edition folder (it contains edition.json)")
        if d:
            if not (Path(d) / "edition.json").exists():
                return messagebox.showerror("ThinkTrim", "That folder has no edition.json.")
            self.remember(edition=d)
            self.edition_changed()

    def load_pack(self):
        start = engines.BASE / "packs"
        f = filedialog.askopenfilename(title="Choose a ThinkTrim pack", filetypes=[("ThinkTrim pack", "*.ttpack")],
                                       initialdir=str(start) if start.is_dir() else None)
        if not f:
            return
        if not messagebox.askokcancel("ThinkTrim", "Only load packs from people you trust. Continue?"):
            return
        self.status.config(text="Unpacking...")

        def done(folder):
            self.remember(edition=str(folder), where="local")
            self.where.set("local")
            self.edition_changed()
            self.status.config(text="Pack loaded.")
        self.background(lambda: engines.import_pack(f, Path(self.settings["engine"]) / "editions"), done)

    def save_pack(self):
        folder = self.settings["edition"]
        if not folder or folder.startswith("cloud:"):
            return messagebox.showinfo("ThinkTrim", "Choose an edition on this computer first (download a cloud one on the Prepare tab).")
        f = filedialog.asksaveasfilename(title="Save the pack as", defaultextension=".ttpack", filetypes=[("ThinkTrim pack", "*.ttpack")],
                                         initialfile=f"{Path(folder).parent.name}-{Path(folder).name}.ttpack")
        if f:
            self.status.config(text="Saving the pack...")
            self.background(lambda: engines.export_pack(folder, f), lambda p: self.status.config(text=f"Saved: {p.name}"))

    def edition_changed(self):
        self.remember(preset=self.preset.get())
        self.close_server()
        self.edition_label.config(text=self.settings["edition"][-48:] or "none chosen")

    def show_card(self):
        folder = self.settings["edition"]
        if not folder:
            return
        if folder.startswith("cloud:"):
            work = lambda: self.runner().run(f"cat ~/thinktrim/src/{engines.Cloud._folder(folder)}/report_card.md")
        else:
            work = lambda: (Path(folder) / "report_card.md").read_text(encoding="utf-8")
        self.background(work, lambda text: (put(self.answer, text), self.answer.see("1.0")))

    def close_server(self):
        if self.server:
            self.server.close()
        self.server, self.server_key = None, None

    def edition_server(self, folder: str, preset: str, plain: bool):
        """Called from the worker thread. llama.cpp is restarted to switch between the edition and the unchanged model."""
        cloud = folder.startswith("cloud:")
        if self.server and self.server.alive() and self.server_key and self.server_key[:2] == (folder, preset):
            if self.server.plain_supported or self.server_key[2] == plain:
                return self.server
        self.close_server()
        if cloud != (self.settings["where"] == "cloud"):
            raise RuntimeError("This edition is " + ("on the cloud machine" if cloud else "on this computer") + ": change that on the Computer tab.")
        self.server = self.runner().serve(folder, preset, self.bundled_llama(), plain=plain)
        self.server_key = (folder, preset, plain)
        return self.server

    def ask_edition(self, q: str, runs: list, folder: str, preset: str, coding: bool = False):
        """Runs in the worker thread."""
        self.engine.stop_flag.clear()
        for which in runs:
            plain = which == "plain"
            self.events.put(("clear", None))
            self.events.put(("status", "Starting the model (a large one takes minutes the first time)..."))
            server = self.edition_server(folder, preset, plain)
            r = engines.ask(server, q, True, plain and server.plain_supported, self.engine.stop_flag,
                            lambda t, a, n: self.events.put(("live", (t, a, f"writing... {n} pieces"))), coding)
            self.events.put(("done", (q, which, r)))
            if r["stopped"]:
                break

    # ---------------- ratings ----------------
    def log_path(self, folder: str) -> Path:
        if folder.startswith("cloud:"):
            return engines.LOGS / ("endless-" + folder[6:].replace("/", "-") + ".sqlite")
        return Path(folder) / "endless.sqlite"

    def answered(self, q: str, mode: str, r: dict):
        self.last_request = dt.datetime.now()
        if mode == "edition" and self.settings["endless"]["on"] and not r["stopped"]:
            self.last_answer = (self.settings["edition"], self.preset.get(), q, r)
            self.rate_b.config(state="normal")

    def save_rating(self):
        if not self.last_answer:
            return
        folder, preset, q, r = self.last_answer
        engines.LOGS.mkdir(parents=True, exist_ok=True)
        store = logstore.LogStore(self.log_path(folder))
        rid = store.add(q, r["answer"], r["think_tokens"], preset, folder, r["thinking"])
        store.rate(rid, self.right.get() == "yes", self.length.get())
        store.db.close()
        self.last_answer = None
        self.rate_b.config(state="disabled")
        self.status.config(text="Rating saved on this computer.")

    # ---------------- Computer ----------------
    def build_computer(self, page):
        label(page, "Where should models be prepared and run?").pack(fill="x")
        self.where = tk.StringVar(value=self.settings["where"])
        r = row(page, (4, 0))
        for v, t in (("local", "This computer"), ("cloud", "My cloud GPU")):
            radio(r, t, self.where, v, self.where_changed).pack(side="left", padx=(0, 12))
        self.hw_label = label(page, "Looking at this computer's hardware...", SMALL, MUTED)
        self.hw_label.pack(fill="x", pady=(8, 0))
        label(page, "This computer", BOLD).pack(fill="x", pady=(12, 0))
        r = row(page, (4, 0))
        label(r, "Engine folder", SMALL).pack(side="left")
        self.engine_dir = tk.StringVar(value=self.settings["engine"])
        entry(r, self.engine_dir, 48).pack(side="left", padx=(8, 0))
        button(r, "Choose...", lambda: self.pick(self.engine_dir, filedialog.askdirectory)).pack(side="left", padx=(8, 0))
        label(page, "The app runs programs from this folder: choose one only you can change. Needs Python 3.11+ and a few GB of downloads.", SMALL, MUTED).pack(fill="x", pady=(4, 0))
        label(page, "My cloud GPU (a rented Linux machine)", BOLD).pack(fill="x", pady=(12, 0))
        r = row(page, (4, 0))
        label(r, "Connection", SMALL).pack(side="left")
        self.ssh_text = tk.StringVar(value=self.settings["ssh"])
        entry(r, self.ssh_text, 48).pack(side="left", padx=(8, 0))
        r = row(page, (4, 0))
        label(r, "Key file", SMALL).pack(side="left")
        self.key_file = tk.StringVar(value=self.settings["key"])
        entry(r, self.key_file, 48).pack(side="left", padx=(8, 0))
        button(r, "Choose...", lambda: self.pick(self.key_file, filedialog.askopenfilename)).pack(side="left", padx=(8, 0))
        label(page, "Paste  user@host  or  ssh -p PORT user@host . The app uses your SSH key and never asks for a password. "
                    "Your questions are sent to that machine. You rent and delete it yourself; it costs money until you do.",
              SMALL, MUTED, wraplength=820).pack(fill="x", pady=(4, 0))
        r = row(page, (12, 0))
        button(r, "Set up the engine", self.setup_engine, primary=True).pack(side="left")
        self.setup_status = label(r, "", SMALL, MUTED)
        self.setup_status.pack(side="left", padx=(12, 0))
        f, self.setup_log = textbox(page, 6)
        self.setup_log.config(font=("Consolas", 9))
        f.pack(fill="both", expand=True, pady=(8, 0))
        self.hw = {"gpu": "?", "nvidia_gb": 0.0, "ram_gb": 0.0}
        self.background(engines.hardware, self.show_hardware, self.setup_status)

    def show_hardware(self, hw):
        self.hw = hw
        nv = f" ({hw['nvidia_gb']:.0f} GB)" if hw["nvidia_gb"] else ""
        self.hw_label.config(text=f"This computer: graphics {hw['gpu']}{nv}; memory {hw['ram_gb']:.0f} GB.")

    @staticmethod
    def pick(var, dialog):
        v = dialog()
        if v:
            var.set(v)

    def where_changed(self):
        self.close_server()
        self.remember(where=self.where.get())

    def save_computer(self):
        self.remember(where=self.where.get(), engine=self.engine_dir.get().strip(), ssh=self.ssh_text.get().strip(), key=self.key_file.get().strip())

    def setup_engine(self):
        self.save_computer()
        if not messagebox.askokcancel("ThinkTrim", "This downloads several GB of software onto " +
                                      ("your cloud machine." if self.settings["where"] == "cloud" else self.settings["engine"] + ".") + " Continue?"):
            return
        self.close_server()
        self.setup_status.config(text="Setting up...")
        self.background(lambda: self.runner().setup(), lambda job: self.follow(job, self.setup_log, self.setup_status), self.setup_status)

    def follow(self, job, box, status, finished=None):
        """Show a job's log until it ends."""
        def poll():
            return job.running(), job.tail()

        def show(result):
            running, text = result
            put(box, text)
            if running:
                status.config(text="Working...")
                self.root.after(5000, lambda: self.background(poll, show, status))
            else:
                status.config(text="Done." if "== finished" in text or "update " in text else "Stopped. Read the log below.")
                if finished:
                    finished(text)
        self.background(poll, show, status)

    # ---------------- Prepare ----------------
    def build_prepare(self, page):
        label(page, "Prepare an edition for a model. It is done once per model and can take many hours; Pause keeps what is done.").pack(fill="x")
        r = row(page)
        label(r, "Model", SMALL).pack(side="left")
        self.model_name = tk.StringVar(value="Qwen/Qwen3-0.6B")
        entry(r, self.model_name, 40).pack(side="left", padx=(8, 0))
        button(r, "Folder...", lambda: self.pick(self.model_name, filedialog.askdirectory)).pack(side="left", padx=(8, 0))
        r = row(page)
        label(r, "Edition", SMALL).pack(side="left")
        self.edition_kind = tk.StringVar(value="baked-lite")
        menu(r, self.edition_kind, engines.EDITIONS, command=lambda _: self.describe()).pack(side="left", padx=(8, 0))
        label(r, "Size", SMALL).pack(side="left", padx=(12, 0))
        self.size = tk.StringVar(value="quick")
        menu(r, self.size, ("quick", "standard")).pack(side="left", padx=(8, 0))
        self.four_bit = tk.BooleanVar(value=False)
        check(r, "4-bit (less memory, NVIDIA)", self.four_bit).pack(side="left", padx=(12, 0))
        r = row(page, (4, 0))
        self.coding = tk.BooleanVar(value=False)
        check(r, "include coding questions", self.coding).pack(side="left")
        label(r, "needs Docker Desktop here, or a Linux cloud machine; about 300 MB more to download", SMALL, MUTED).pack(side="left", padx=(8, 0))
        self.edition_text = label(page, "", SMALL, MUTED)
        self.edition_text.pack(fill="x", pady=(4, 0))
        r = row(page)
        button(r, "Start / continue", self.prepare_start, primary=True).pack(side="left")
        button(r, "Pause", self.prepare_pause).pack(side="left", padx=(8, 0))
        self.use_b = button(r, "Use this edition", self.use_prepared)
        self.use_b.pack(side="left", padx=(8, 0))
        self.use_b.config(state="disabled")
        button(r, "Download from cloud", self.download).pack(side="left", padx=(8, 0))
        self.prepare_status = label(page, "", SMALL, MUTED)
        self.prepare_status.pack(fill="x", pady=(6, 0))
        f, self.prepare_log = textbox(page, 12)
        self.prepare_log.config(font=("Consolas", 9))
        f.pack(fill="both", expand=True, pady=(8, 0))
        self.describe()

    def describe(self):
        self.edition_text.config(text=engines.EDITIONS[self.edition_kind.get()])

    def choice(self) -> tuple:
        return (self.model_name.get().strip(), self.edition_kind.get(), self.size.get(), bool(self.four_bit.get()), bool(self.coding.get()))

    def prepare_start(self):
        self.save_computer()
        choice = self.choice()
        self.prepare_status.config(text="Estimating...")

        def look():
            r = self.runner()
            if r.where == "cloud":
                running = engines.RemoteJob(r, "prepare")
                if running.running():
                    return r, running, ""
            elif self.job and self.job.running():
                return r, self.job, ""
            return r, None, r.estimate(*choice)

        def confirm(found):
            r, job, estimate = found
            if job is None:
                fit = engines.advice(choice[0], self.hw) if r.where == "local" else ""
                if not messagebox.askokcancel("ThinkTrim", f"{estimate}\n\n{fit}\n\nStart now?"):
                    return self.prepare_status.config(text="Not started.")
                self.close_server()
                self.engine.close()
                return self.background(lambda: r.prepare(*choice), lambda j: watch(r, j), self.prepare_status)
            watch(r, job)

        def watch(r, job):
            self.job = job
            self.use_b.config(state="disabled")

            def finished(text):
                if "== finished" in text:
                    self.prepared = r.result(*choice)
                    self.use_b.config(state="normal")
            self.follow(job, self.prepare_log, self.prepare_status, finished)
        self.background(look, confirm, self.prepare_status)

    def prepare_pause(self):
        if self.job:
            self.background(self.job.stop, None, self.prepare_status)

    def use_prepared(self):
        if self.prepared:
            self.remember(edition=str(self.prepared))
            self.source.set("edition")
            self.source_changed()
            self.edition_changed()
            self.show("Ask")

    def download(self):
        self.save_computer()
        folder = str(self.prepared or self.settings["edition"])
        if not folder.startswith("cloud:"):
            return messagebox.showinfo("ThinkTrim", "There is no cloud edition to download yet.")
        self.prepare_status.config(text="Downloading (can be many GB)...")
        to = Path(self.settings["engine"]) / "editions"
        self.background(lambda: engines.Cloud(self.settings["ssh"], self.settings["key"]).download(folder, to),
                        lambda d: self.prepare_status.config(text=f"Saved to {d}"), self.prepare_status)

    # ---------------- Endless ----------------
    def build_endless(self, page):
        e = self.settings["endless"]
        label(page, "Endless adjusts a Lite, Full Lite or Full edition from the answers you rate. It is off unless you switch it on.").pack(fill="x")
        label(page, f"An update needs {engines.MIN_NEW} newly rated answers and is applied only if it passes the safety check on the "
                    "edition's fixed questions. Ratings stay on this computer (and your cloud machine, if the edition is there).",
              SMALL, MUTED, wraplength=820).pack(fill="x", pady=(4, 0))
        self.endless_on = tk.BooleanVar(value=e["on"])
        self.endless_idle = tk.BooleanVar(value=e["idle"])
        r = row(page)
        check(r, "Endless on", self.endless_on, self.save_endless).pack(side="left")
        check(r, "only when I have not asked anything for 10 minutes", self.endless_idle, self.save_endless).pack(side="left", padx=(12, 0))
        r = row(page)
        label(r, "Allowed hours: from", SMALL).pack(side="left")
        self.t_start, self.t_end = tk.StringVar(value=e["start"]), tk.StringVar(value=e["end"])
        entry(r, self.t_start, 6).pack(side="left", padx=6)
        label(r, "to", SMALL).pack(side="left")
        entry(r, self.t_end, 6).pack(side="left", padx=6)
        button(r, "Save", self.save_endless).pack(side="left", padx=(8, 0))
        r = row(page)
        button(r, "Update now", lambda: self.run_endless(manual=True), primary=True).pack(side="left")
        button(r, "Go back to the original", self.endless_original).pack(side="left", padx=(8, 0))
        self.endless_status = label(r, "", SMALL, MUTED)
        self.endless_status.pack(side="left", padx=(12, 0))
        f, self.endless_log = textbox(page, 10)
        self.endless_log.config(font=("Consolas", 9))
        f.pack(fill="both", expand=True, pady=(8, 0))
        self.root.after(60_000, self.endless_tick)

    def save_endless(self):
        try:
            for v in (self.t_start, self.t_end):
                dt.datetime.strptime(v.get().strip(), "%H:%M")
        except ValueError:
            return self.endless_status.config(text="Write hours as 01:00")
        self.remember(endless={"on": bool(self.endless_on.get()), "idle": bool(self.endless_idle.get()),
                               "start": self.t_start.get().strip(), "end": self.t_end.get().strip()})
        if not self.settings["endless"]["on"] and self.endless_job:
            self.background(self.endless_job.stop, None, self.endless_status)
        self.endless_status.config(text="Saved.")

    def rated_count(self, folder: str, preset: str) -> int:
        path = self.log_path(folder)
        if not path.exists():
            return 0
        store = logstore.LogStore(path)
        n = len(store.rated(preset))
        store.db.close()
        if not folder.startswith("cloud:"):
            state = Path(folder) / f"endless/{preset}.json"
            if state.exists():
                n -= json.loads(state.read_text(encoding="utf-8"))["used"]
        return n

    def run_endless(self, manual=False):
        folder, preset = self.settings["edition"], self.settings["preset"]
        if not folder:
            return self.endless_status.config(text="Choose an edition on the Ask tab first.")
        n = self.rated_count(folder, preset)
        if n < engines.MIN_NEW:
            return self.endless_status.config(text=f"{n} new rated answers; {engines.MIN_NEW} are needed.")
        if self.busy or (self.endless_job and self.endless_job.running()):
            return
        self.close_server()
        self.endless_tried = n
        self.background(lambda: self.runner().endless(folder, preset, self.log_path(folder)), self.watch_endless, self.endless_status)

    def watch_endless(self, job):
        self.endless_job = job
        self.follow(job, self.endless_log, self.endless_status)

    def endless_original(self):
        folder, preset = self.settings["edition"], self.settings["preset"]
        if folder:
            self.close_server()
            self.background(lambda: self.runner().original(folder, preset), lambda t: self.endless_status.config(text=t[-100:]), self.endless_status)

    def endless_tick(self):
        """Every minute: run inside the allowed hours, stop (keeping progress) outside them."""
        e = self.settings["endless"]
        rules = scheduler.Rules(require_idle=e["idle"])
        allowed = scheduler.run_allowed(dt.datetime.now(), e["on"], [scheduler.Window(scheduler.DAYS, e["start"], e["end"])],
                                        self.last_request, os.name != "nt" or engines.on_ac_power(), rules)
        running = bool(self.endless_job and getattr(self.endless_job, "proc", None) and self.endless_job.running())
        if allowed and not running and self.settings["edition"] and not (self.job and getattr(self.job, "proc", None) and self.job.running()):
            if self.rated_count(self.settings["edition"], self.settings["preset"]) > self.endless_tried:
                self.run_endless()
        elif not allowed and self.endless_job:
            job, self.endless_job, self.endless_tried = self.endless_job, None, 0
            self.background(job.stop, None, self.endless_status)
        self.root.after(60_000, self.endless_tick)
