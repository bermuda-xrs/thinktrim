"""S2.1 / S3.1: download and normalise benchmark and training questions into JSONL. NOT RUN (needs network + `datasets`).
Row format: {id, domain, question, gold | tests | (task, entry), meta}. Field names below are from memory of each
dataset card: TODO verify on the instance in S2.1/S3.1 (the dry-run lists what would be fetched).
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import sys
import zlib
from pathlib import Path

from eval.checkers import extract_boxed
from tt.common import ROOT, Plan, add_dry_run, load, show


class _StrOnly(pickle.Unpickler):
    """LCB stores private tests as base64(zlib(pickle(str))). A pickled str needs no globals, so refuse every
    global lookup: this blocks code execution from a tampered dataset file."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def _unpack_private(s: str) -> str:
    import io
    return _StrOnly(io.BytesIO(zlib.decompress(base64.b64decode(s.encode())))).load()


def _write(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def fetch_rows(dataset: str, config: str, split: str, offset: int = 0, length: int = 100) -> list[dict]:
    """Rows from the public Hugging Face datasets server (no account, no download of whole files)."""
    import urllib.parse
    import urllib.request
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    d = json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60))
    return [r["row"] for r in d["rows"]]


def math500():
    from datasets import load_dataset
    return [{"id": f"math500-{i}", "domain": "math", "question": r["problem"], "gold": r["answer"],
             "meta": {"subject": r.get("subject"), "level": r.get("level")}}
            for i, r in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test"))]


def aime():
    from datasets import load_dataset
    d = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    rows = [{"id": f"aime2024-{i}", "domain": "math", "question": r["Problem"], "gold": str(r["Answer"])} for i, r in enumerate(d)]
    for cfg in ("AIME2025-I", "AIME2025-II"):                                  # TODO verify config names
        rows += [{"id": f"aime2025-{cfg}-{i}", "domain": "math", "question": r["question"], "gold": str(r["answer"])}
                 for i, r in enumerate(load_dataset("opencompass/AIME2025", cfg, split="test"))]
    return rows


def lcb(after_date: str):
    """Script-based dataset: read the raw jsonl files. Keeps problems with contest_date > after_date (D4)."""
    from huggingface_hub import hf_hub_download, list_repo_files
    rows = []
    for fn in [f for f in list_repo_files("livecodebench/code_generation_lite", repo_type="dataset") if f.startswith("test") and f.endswith(".jsonl")]:
        for line in open(hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset"), encoding="utf-8"):
            r = json.loads(line)
            if str(r["contest_date"])[:10] <= after_date:
                continue
            tests = json.loads(r["public_test_cases"])
            try:                                                           # private tests are base64(zlib(pickle(json)))
                tests += json.loads(_unpack_private(r["private_test_cases"]))
            except Exception:
                tests += json.loads(r["private_test_cases"]) if r["private_test_cases"].startswith("[") else []
            fn_name = (json.loads(r["metadata"]) if r.get("metadata") else {}).get("func_name")
            conv = [({"type": "call", "fn": fn_name, "args": [json.loads(x) for x in t["input"].splitlines()], "expected": json.loads(t["output"])}
                     if t["testtype"] == "functional" else {"type": "stdin", "input": t["input"], "output": t["output"]}) for t in tests]
            q = r["question_content"] + (f"\n\nStarter code:\n{r['starter_code']}" if r.get("starter_code") else "")
            rows.append({"id": f"lcb-{r['question_id']}", "domain": "code", "question": q, "tests": conv,
                         "meta": {"date": str(r["contest_date"])[:10], "platform": r.get("platform")}})
    return rows


def math_train():
    from datasets import concatenate_datasets, get_dataset_config_names, load_dataset
    subs = get_dataset_config_names("EleutherAI/hendrycks_math")
    d = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", s, split="train") for s in subs])
    return [{"id": f"mathtr-{i}", "domain": "math", "question": r["problem"], "gold": extract_boxed(r["solution"])}
            for i, r in enumerate(d) if extract_boxed(r["solution"])]


def taco_row(r: dict, max_tests: int = 10) -> dict | None:
    """One TACO record -> our format, or None if it has no usable tests. input_output is a JSON string {inputs, outputs, fn_name?}.
    Checked 29 Nov 2026: columns and the stdin shape against 6 real rows (tests/fixtures/taco_rows.json: inputs/outputs are
    strings); the call shape against TACO's own harness (FlagOpen/TACO metrics/testing_util.py: `method(*inputs)`, and the result
    is accepted if it equals `outputs` or `outputs[0]`, tuples compared as lists). No real fn_name row has been seen yet."""
    try:
        io = json.loads(r["input_output"])
        ins, outs, fn = io["inputs"], io["outputs"], io.get("fn_name")
    except Exception:
        return None
    if not ins or len(ins) != len(outs):
        return None
    join = lambda x: x if isinstance(x, str) else "\n".join(map(str, x))
    tests = [({"type": "call", "fn": fn, "args": a if isinstance(a, list) else [a],
               "expected": o, "alt": o[0] if isinstance(o, list) and o else None}
              if fn else {"type": "stdin", "input": join(a), "output": join(o)})
             for a, o in list(zip(ins, outs))[:max_tests]]
    q = r["question"] + (f"\n\nStarter code:\n{r['starter_code']}" if r.get("starter_code") else "")
    return {"domain": "code", "question": q, "tests": tests, "meta": {"difficulty": r.get("difficulty")}}


def taco_train(max_tests: int = 10, limit: int | None = None):
    """TACO train parquet (ALL/train-*), apache-2.0. Columns verified from the parquet schema (9 files of about 287 MB; the
    input_output column alone is ~125 MB per row group, so the full set is a multi-GB download)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files("BAAI/TACO", repo_type="dataset") if f.startswith("ALL/train-") and f.endswith(".parquet"))
    rows = []
    for f in files:
        for r in pd.read_parquet(hf_hub_download("BAAI/TACO", f, repo_type="dataset")).to_dict("records"):
            row = taco_row(r, max_tests)
            if row:
                rows.append({"id": f"taco-{len(rows)}", **row})
                if limit and len(rows) >= limit:
                    return rows
    return rows


def logic_train(n: int, tasks: list[str], seed: int = 0):
    import reasoning_gym as rg
    per = max(1, n // len(tasks))
    return [{"id": f"rg-{t}-{i}", "domain": "logic", "question": e["question"], "task": t, "entry": e}
            for t in tasks for i, e in enumerate(rg.create_dataset(t, size=per, seed=seed))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--only", default="math500,aime,lcb,math_train,taco,logic_train")
    add_dry_run(ap)
    a = ap.parse_args(argv)
    cfg = load("datasets.json")
    if a.dry_run:
        show(Plan("S2.1/S3.1 dataset preparation (network + CPU, no GPU)",
                  [f"fetch {k}: {v.get('id', v.get('package'))}" for k, v in {**cfg['eval'], **cfg['train']}.items()] +
                  ["LCB window: " + str(cfg["lcb_window"]["status"]),
                   "TACO: parquet columns from the dataset card (unverified until the first run)"]))
        return 0
    out, only = Path(a.out), a.only.split(",")
    after = cfg["lcb_window"]["after_date"]
    if "math500" in only:
        _write(math500(), out / "eval/math500.jsonl")
    if "aime" in only:
        _write(aime(), out / "eval/aime.jsonl")
    if "lcb" in only:
        rows = lcb(after)
        _write(rows, out / "eval/lcb.jsonl")
        print(f"LCB problems after {after}: {len(rows)}")
        if len(rows) < 100:
            sys.exit(f"STOP (owner rule): only {len(rows)} LiveCodeBench problems after {after}; fewer than 100. Tell the owner and wait.")
    if "math_train" in only:
        _write(math_train(), out / "train/math_all.jsonl")
    if "taco" in only:
        _write(taco_train(), out / "train/code_all.jsonl")
    if "logic_train" in only:
        tasks = cfg["train"]["logic"]["tasks"]
        _write(logic_train(500, tasks), out / "train/logic_all.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
