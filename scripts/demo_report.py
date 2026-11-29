"""Build the demo page and chart from data/demo/ results. Every verdict sentence is computed from the numbers: if steering did not
help, the page says so. Output: docs/demo/index.html, docs/demo/tokens_vs_accuracy.png, reports/demo_small_model.md."""
from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import stats  # noqa: E402
from prep import segment  # noqa: E402
from tt.common import ROOT  # noqa: E402

DATA, OUT = ROOT / "data/demo", ROOT / "docs/demo"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def aligned(rows, name):
    qs, acc = stats.per_question([r for r in rows if r["config"] == name])
    _, tk = stats.per_question([r for r in rows if r["config"] == name], "think_tokens")
    return qs, acc, tk


def rechecking(rows, name, tok, boundary):
    """Mean number of thoughts per trace that start with 'Wait'/'Alternatively' (or contain the SEAL keywords): the behaviour steering targets."""
    counts = []
    for r in rows:
        if r["config"] == name and "think_ids" in r:
            labs = [t["label"] for t in segment.label_trace(tok, r["think_ids"], boundary)]
            counts.append(sum(l != "execution" for l in labs))
    return float(np.mean(counts)) if counts else None


def pm(t, unit=""):
    return f"{t[0]:+.1f}{unit} ({t[1]:+.1f} to {t[2]:+.1f})"


def main():
    reg = json.load(open(DATA / "preregistered.json"))
    rows = jl(DATA / "eval_rows.jsonl") + jl(DATA / "cap_rows.jsonl")
    names = ["full"] + [c["name"] for c in reg["configs"]] + sorted({r["config"] for r in rows if r["config"].startswith("cap~")})
    qs0, acc_full, tok_full = aligned(rows, "full")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / ".tools/qwen3-0.6b")
    boundary = [i for i in tok.get_vocab().values() if "\n\n" in tok.decode([i])]
    res = {}
    for n in names:
        qs, acc, tk = aligned(rows, n)
        if qs != qs0:
            continue
        rs = [r for r in rows if r["config"] == n]
        res[n] = {"acc": stats.ci(acc), "tokens": float(tk.mean()), "trunc": float(np.mean([r["finish"] == "length" for r in rs])), "acc_q": acc, "tok_q": tk,
                  "recheck": rechecking(rows, n, tok, boundary) if not n.startswith("cap~") else None,
                  "tok_ratio": stats.ratio_ci(tk, np.maximum(tok_full, 1e-9)) if n != "full" else None,
                  "dacc": stats.paired_diff(acc, acc_full) if n != "full" else None}
    head = reg["headline"]
    h = res[head]
    cap_name = f"cap~{head}"
    cap = res.get(cap_name)
    # ---- computed verdict ----
    r_pt, r_lo, r_hi = h["tok_ratio"]
    d_pt, d_lo, d_hi = h["dacc"]
    verdict = []
    if r_hi < 1:
        verdict.append(f"Steering ({head}) used <b>{100 * (1 - r_pt):.0f}% fewer thinking tokens</b> than the unsteered model on the same {len(qs0)} questions (95% interval: {100 * (1 - r_hi):.0f}% to {100 * (1 - r_lo):.0f}% fewer).")
    else:
        verdict.append(f"Steering ({head}) did <b>not</b> clearly reduce thinking tokens (ratio {r_pt:.2f}, 95% interval {r_lo:.2f} to {r_hi:.2f}).")
    if d_pt >= -1 and d_lo >= -2.5:
        verdict.append("Accuracy stayed within the plan's tolerance (change at least -1 point, lower bound at least -2.5).")
    elif d_hi < 0:
        verdict.append(f"Accuracy <b>dropped</b>: {pm(h['dacc'], ' points')}.")
    else:
        verdict.append(f"Accuracy change was {pm(h['dacc'], ' points')}: not distinguishable from no change, but the interval is wide (this is {len(qs0)} questions), so a real drop of up to {abs(d_lo):.0f} points cannot be ruled out.")
    if cap:
        c_pt, c_lo, c_hi = stats.paired_diff(h["acc_q"], cap["acc_q"])
        verdict.append(f"Against a plain token cap that uses the same number of thinking tokens, steering scored {pm((c_pt, c_lo, c_hi), ' points')} " +
                       ("(better, interval above zero)." if c_lo > 0 else "(worse, interval below zero)." if c_hi < 0 else "(no detectable difference)."))
    # ---- chart ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=140)
    style = lambda n: ("black", "o") if n == "full" else ("#888", "s") if n.startswith("cap~") else ("#1f77b4", "o")
    for n, o in res.items():
        c, m = style(n)
        a, lo, hi = o["acc"]
        ax.errorbar(o["tokens"], a, yerr=[[a - lo], [hi - a]], fmt=m, color=c, capsize=3, ms=7)
        ax.annotate(n.replace("cap~", "cap "), (o["tokens"], a), textcoords="offset points", xytext=(6, 6), fontsize=7, color=c)
    ax.set_xlabel("mean thinking tokens per answer (lower is faster)")
    ax.set_ylabel("accuracy on held-out MATH-500 questions, % (95% CI)")
    ax.set_title(f"Qwen3-0.6B on a laptop CPU: {len(qs0)} questions, levels 1-3", fontsize=10)
    ax.grid(alpha=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "tokens_vs_accuracy.png")
    png = base64.b64encode((OUT / "tokens_vs_accuracy.png").read_bytes()).decode()
    # ---- table ----
    def row(n, o):
        a, lo, hi = o["acc"]
        rr = "-" if o["tok_ratio"] is None else f"{o['tok_ratio'][0]:.2f} ({o['tok_ratio'][1]:.2f} to {o['tok_ratio'][2]:.2f})"
        da = "-" if o["dacc"] is None else pm(o["dacc"])
        rc = "-" if o["recheck"] is None else f"{o['recheck']:.1f}"
        return f"<tr><td>{html.escape(n)}</td><td>{a:.1f} ({lo:.1f} to {hi:.1f})</td><td>{o['tokens']:.0f}</td><td>{rr}</td><td>{da}</td><td>{rc}</td><td>{o['trunc'] * 100:.0f}%</td></tr>"
    table = "".join(row(n, o) for n, o in res.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ThinkTrim small-model demo</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}}table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border:1px solid #ccc;padding:5px 7px;text-align:left}}th{{background:#f3f3f3}}.box{{background:#fff7e0;border:1px solid #e6c875;padding:10px 14px;border-radius:6px}}
.v{{background:#eef6ff;border:1px solid #9cc3ec;padding:10px 14px;border-radius:6px}}img{{max-width:100%}}</style></head><body>
<h1>ThinkTrim: small-model demo</h1>
<p>Reasoning models think at length before answering, and much of it is rechecking. ThinkTrim adds a learned direction to the model's hidden states
(no retraining) to make it check less. This page is a <b>real run on a small real model</b>, Qwen3-0.6B, on a laptop CPU through llama.cpp,
using the same control-vector file a user would load. Every number below was measured here.</p>
<div class="v"><h3>Result</h3><p>{' '.join('<p>' + v + '</p>' for v in verdict)}</p></div>
<div class="box"><h3>What this does not show</h3><ul>
<li>It is <b>not</b> Qwen3.8-27B (the plan's target). Different, much smaller model; results do not transfer automatically. The 27B run needs a GPU and is not done.</li>
<li>Only {len(qs0)} held-out questions, one sample each, easy and medium difficulty (MATH levels 1-3): the intervals are wide and hard problems (the plan's real risk) were not tested.</li>
<li>One steering design (a constant direction at layers {reg['layers'][0]} to {reg['layers'][1]}), settings chosen on separate training questions and registered before the test (data/demo/preregistered.json). Truncated answers count as wrong for every method.</li></ul></div>
<h3>Thinking tokens vs accuracy</h3><img src="data:image/png;base64,{png}" alt="chart">
<h3>Numbers</h3><table><tr><th>configuration</th><th>accuracy % (95% CI)</th><th>thinking tokens</th><th>tokens vs unsteered (95% CI)</th><th>accuracy vs unsteered, points (95% CI)</th><th>rechecking thoughts per answer</th><th>cut off</th></tr>{table}</table>
<p style="font-size:12px;color:#555">full = unsteered model. cap~X = a plain token cap tuned to use as many thinking tokens as X. "Rechecking thoughts" = paragraphs flagged by the plan's keyword rules (starting with "Wait" or "Alternatively", or containing "let me check"). Intervals: paired bootstrap over questions.</p>
<p style="font-size:12px;color:#555">Reproduce: <code>python scripts/demo_small.py data|traces|direction|sweep|eval|caps|report</code> then <code>python scripts/demo_report.py</code>. Code and tests: github.com/bermuda-xrs/thinktrim.</p>
</body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    md = ["# Small-model demo (Qwen3-0.6B, laptop CPU, llama.cpp)", "", *[re_strip(v) for v in verdict], "", "See docs/demo/index.html for the chart. Not Qwen3.8-27B; small sample.", ""]
    (ROOT / "reports/demo_small_model.md").write_text("\n\n".join(md), encoding="utf-8")
    print("\n".join(re_strip(v) for v in verdict))


def re_strip(s):
    import re
    return re.sub(r"<[^>]+>", "", s)


if __name__ == "__main__":
    main()
