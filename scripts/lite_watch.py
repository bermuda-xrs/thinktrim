"""Live view of the Lite CPU run (scripts/lite_cpu.py run). Reads result files only. Ctrl+C stops watching, not the job."""
import json
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1] / "data/lite_cpu"


def count(p):
    return sum(1 for l in open(p, encoding="utf-8")) if p.exists() else 0


def job():
    import psutil
    out = []
    for p in psutil.process_iter(["name", "cmdline"]):
        name, cmd = (p.info["name"] or "").lower(), " ".join(p.info["cmdline"] or [])
        if name.startswith("llama-server") or (name.startswith("python") and "lite_cpu.py" in cmd and " run" in cmd):
            out.append(p)
    return out


def cpu_seconds(ps):
    total = 0.0
    for p in ps:
        try:
            total += sum(p.cpu_times()[:2])
        except Exception:
            pass
    return total


def main():
    import psutil
    last, idle = None, 0.0
    while True:
        ps = job()
        now, c = time.time(), cpu_seconds(ps)
        use = None if last is None else max(0.0, c - last[1]) / (now - last[0]) / psutil.cpu_count() * 100
        last = (now, c)
        idle = idle + 10 if use is not None and use < 5 else 0
        stage = (W / "stage.txt").read_text(encoding="utf-8") if (W / "stage.txt").exists() else "not started"
        files = [p for p in W.rglob("*.jsonl") if "questions" not in p.parts]
        age = (now - max(p.stat().st_mtime for p in files)) / 60 if files else None
        lines = [f"Lite CPU run (Qwen3-0.6B)   {time.strftime('%H:%M:%S')}", f"stage: {stage}",
                 f"processes: {len(ps)}   CPU use: {'...' if use is None else f'{use:.0f}%'}   free RAM: {psutil.virtual_memory().available / 1e9:.1f} GB",
                 "last saved answer: " + ("none yet" if age is None else f"{age:.0f} min ago")]
        if not ps and stage != "finished":
            lines.append("!! WARNING: the job is NOT running. If the stage is not 'finished', it stopped: check data/lite_cpu/run.log")
        elif idle >= 60:
            lines.append(f"!! WARNING: STALL? almost no CPU use for {idle:.0f} s")
        elif age is not None and age > 45:
            lines.append("!! WARNING: nothing saved for 45 minutes")
        lines.append("")
        targets = {"llama/direction_traces.jsonl": 72, "llama/selection.jsonl": 48, "llama/test.jsonl": 90, "llama/latency.jsonl": 24,
                   "hf/settled_answers.jsonl": None, "hf/selection.jsonl": 60, "hf/test.jsonl": 120, "hf/latency.jsonl": 30}
        for f, t in targets.items():
            n = count(W / f)
            if n:
                bar = "" if not t else "[" + "#" * int(30 * min(n / t, 1)) + "." * (30 - int(30 * min(n / t, 1))) + "]"
                lines.append(f"{f:30s} {n:4d}" + (f" / about {t:<4d} {bar}" if t else ""))
        rows = [json.loads(l) for l in open(W / "llama/direction_traces.jsonl", encoding="utf-8")] if count(W / "llama/direction_traces.jsonl") else []
        if rows:
            lines.append(f"direction answers so far: {100 * sum(r['correct'] for r in rows) / len(rows):.0f}% correct, "
                         f"mean thinking {sum(r['think_tokens'] for r in rows) / len(rows):.0f} tokens, {sum(r['finish'] == 'length' for r in rows)} cut off")
        print("\x1b[2J\x1b[H" + "\n".join(lines), flush=True)
        if "--once" in sys.argv:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
