"""Endless background jobs (S13.4, S13.6): a windowed job runner with checkpoint and resume, the shadow-comparison job,
and the command-line rating loop. Units of work must be short (one question) so a returning developer is served within
seconds: the scheduler is consulted before EVERY unit. Pure logic: the model runs are passed in as functions."""
from __future__ import annotations

import json
from pathlib import Path

from endless import update
from endless.scheduler import Scheduler


def run_job(sched: Scheduler, units: list, process, now, last_request, on_power, checkpoint: Path) -> str:
    """Process units in order, resuming from the checkpoint. now/last_request/on_power are zero-argument callables.
    Returns 'done' or 'paused'. A unit is never started unless the scheduler says run at that moment."""
    done = json.loads(checkpoint.read_text())["next"] if checkpoint.exists() else 0
    while done < len(units):
        if sched.tick(now(), last_request(), on_power()) != "run":
            checkpoint.write_text(json.dumps({"next": done}))
            return "paused"
        process(units[done])
        done += 1
        checkpoint.write_text(json.dumps({"next": done}))
    checkpoint.write_text(json.dumps({"next": done}))
    return "done"


def shadow_job(store, reference_answer, same, checkable, check) -> int:
    """For logged answers with no shadow label yet: rerun the reference model (full thinking), label with the Section 5.1
    table, and store the label. reference_answer(question) -> str; same(a, b) -> bool; checkable(question) -> bool;
    check(question, answer) -> bool. Returns how many rows were labelled."""
    n = 0
    for row in store.without_shadow():
        ref = reference_answer(row["question"])
        ok = checkable(row["question"])
        label = update.shadow_label(same(row["answer"], ref), ok, check(row["question"], row["answer"]) if ok else None,
                                    check(row["question"], ref) if ok else None)
        store.set_shadow(row["id"], label)
        n += 1
    return n


def rate_interactive(store, input_fn=input, out=print, limit: int = 10) -> int:
    """Show the token count and ask the two questions (correct? length too short / fine / too long). 'q' quits, Enter skips."""
    rated = 0
    for row in store.unrated(limit):
        out(f"\nQ: {row['question']}\nA: {row['answer']}\n({row['think_tokens']} thinking tokens)")
        c = input_fn("correct? [y/n/Enter=skip/q=quit] ").strip().lower()
        if c == "q":
            break
        if c not in ("y", "n"):
            continue
        l = input_fn("thinking length? [s=too short/f=fine/l=too long] ").strip().lower()
        length = {"s": "too short", "f": "fine", "l": "too long"}.get(l)
        if length is None:
            continue
        store.rate(row["id"], c == "y", length)
        rated += 1
    return rated
