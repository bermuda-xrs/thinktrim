"""Baked variant: write the steering effect into the weights, so the result is an ordinary model file (no hooks, stock engines).
G1 baseline only (DECISIONS D22). CPU-tested on tiny random models; never run on Qwen3.8-27B.

Edited matrices (the ones that write into the residual stream): attention output projection (`self_attn.o_proj` on full-attention
layers, `linear_attn.out_proj` on Gated DeltaNet layers) and `mlp.down_proj`. No bias is added, the config is untouched.
Directions: the SAME file the Full tier uses (results/s6/gated.pt: s_hat(l) = unit(execution - reflection/transition) at
boundary tokens, 1-based layer l = row l-1).

B1  directional ablation:  W <- W - alpha * r r^T W,  r = -s_hat(l) (the reflection side; r r^T does not depend on the sign).

B2  Steer2Edit component edits (arXiv 2602.09870; written from the paper and a reading of the authors' code,
    Trustworthy-ML-Lab/Steer2Edit efficient_reasoning/edit.py, which carries no licence: nothing is copied).
    For each component W_i (one attention head's columns of the output projection, or one MLP neuron = one column of down_proj):
      g_i      = cos(v, W_i mu_i)                              (0 if W_i mu_i = 0)
      lambda_i = sign(g_i) max(|g_i| - rho a, 0) / (rho (1 - a))    elastic net; rho_attn, rho_mlp separate; rho <= 0 disables
      head:      W_i <- W_i + lambda_i v k^T,   k = unit(W_i^T v)
      neuron:    w_j <- w_j + lambda_j sign(w_j . v) v
    DIFFERENCES from the paper/code (see reports/baked_report.md):
      1. v is the Full tier's residual-stream direction at boundary tokens, the same for attention and MLP of a layer (owner's
         instruction). The paper uses a separate direction per block output, averaged over all response tokens, shortest vs
         longest 5% of traces.
      2. mu_i is the mean input of the projection at the SAME positions as v (boundary tokens, the two classes weighted 50/50),
         following the code's 0.5 (pos mean + neg mean) at its own direction positions.
      3. Gated DeltaNet layers are not in the paper: a "head" there is one value head's columns of `linear_attn.out_proj`
         (its input is the concatenated, gated and normalised value-head outputs).

CLI (needs a local base model directory; --dry-run prints the plan only):
  python -m export.baked b1 --base DIR --directions gated.pt --layers 26-48 --alpha 0.5 --out OUT [--diff-only] --dry-run
  python -m export.baked b2 --base DIR --directions gated.pt --means mu.pt --layers 26-48 --rho-attn 0.3 --rho-mlp 0.5 --alpha 0.8 --out OUT
  python -m export.baked apply|revert --base DIR --diff baked_diff.safetensors --out OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

from tt.common import ROOT

BASE_ID = "Qwen/Qwen3.8-27B"
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"     # head of the public repo on 2 Dec 2026
DIFF = "baked_diff.safetensors"
MANIFEST = "baked_manifest.json"
NOTICE = "NOTICE_OF_CHANGES.md"


# ---------------- weights access ----------------
class Weights:
    """Lazy, shard-aware read access to the safetensors files of a model directory."""

    def __init__(self, directory):
        from safetensors import safe_open
        self.dir = Path(directory)
        files = sorted(p for p in self.dir.glob("*.safetensors") if p.name != DIFF)
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {self.dir}")
        self._open = {f.name: safe_open(f, framework="pt") for f in files}
        self.where = {k: name for name, h in self._open.items() for k in h.keys()}

    def keys(self):
        return self.where.keys()

    def __getitem__(self, key) -> torch.Tensor:
        return self._open[self.where[key]].get_tensor(key)


def find_key(keys, suffix: str) -> str:
    hits = [k for k in keys if (k == suffix or k.endswith("." + suffix)) and "visual" not in k]
    if len(hits) != 1:
        raise KeyError(f"expected exactly one tensor ending in {suffix!r}, found {hits}")
    return hits[0]


def writers(keys, layer: int) -> dict:
    """The two matrices of 1-based `layer` that write into the residual stream, and the attention kind."""
    i = layer - 1
    lin = [k for k in keys if k.endswith(f"layers.{i}.linear_attn.out_proj.weight")]
    attn = f"layers.{i}.linear_attn.out_proj.weight" if lin else f"layers.{i}.self_attn.o_proj.weight"
    return {"attn": find_key(keys, attn), "kind": "linear_attention" if lin else "full_attention",
            "mlp": find_key(keys, f"layers.{i}.mlp.down_proj.weight")}


def heads(text_cfg: dict, kind: str) -> tuple[int, int]:
    if kind == "full_attention":
        return text_cfg["num_attention_heads"], text_cfg["head_dim"]
    return text_cfg["linear_num_value_heads"], text_cfg["linear_value_head_dim"]


def _unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / v.norm().clamp_min(1e-12)


# ---------------- B1 ----------------
def ablate(W: torch.Tensor, r: torch.Tensor, alpha: float) -> torch.Tensor:
    """W - alpha r r^T W for unit r; computed in float32, returned in W's dtype."""
    W32, r = W.float(), _unit(r)
    return (W32 - alpha * torch.outer(r, r @ W32)).to(W.dtype)


def b1_edit(w, s_hat: torch.Tensor, layers: list[int], alpha: float, embedding: bool = False) -> dict:
    """Returns {tensor name: new tensor} for the changed tensors only. alpha = 0 changes nothing at all."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if alpha == 0.0:
        return {}
    out = {}
    for l in layers:
        k = writers(w.keys(), l)
        for name in (k["attn"], k["mlp"]):
            out[name] = ablate(w[name], -s_hat[l - 1], alpha)
    if embedding:                      # off by default; there is no "embedding layer" direction, so the lowest edited layer's is used
        name = find_key(w.keys(), "embed_tokens.weight")
        out[name] = ablate(w[name].T, -s_hat[min(layers) - 1], alpha).T.contiguous()
    return out


# ---------------- B2 ----------------
def elastic_net(g: torch.Tensor, rho: float, alpha: float) -> torch.Tensor:
    if not 0.0 <= alpha < 1.0:
        raise ValueError("Steer2Edit's alpha must be in [0, 1)")
    if rho is None or rho <= 0:
        return torch.zeros_like(g)
    return torch.sign(g) * (g.abs() - rho * alpha).clamp_min(0) / (rho * (1 - alpha))


def _cos(v: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """cos(v, each column); 0 for a zero column."""
    n = cols.norm(dim=0)
    return torch.where(n > 0, (v @ cols) / n.clamp_min(1e-30), torch.zeros_like(n)).clamp(-1, 1)


def edit_heads(W: torch.Tensor, v: torch.Tensor, mu: torch.Tensor, n_heads: int, d_head: int, rho: float, alpha: float):
    """Rank-1 edit of the selected heads. Returns (new W, [(head, g, lambda)])."""
    if W.shape[1] != n_heads * d_head or mu.shape[0] != W.shape[1]:
        raise ValueError(f"head layout mismatch: W {tuple(W.shape)}, heads {n_heads} x {d_head}, mu {tuple(mu.shape)}")
    W32, v, mu = W.float().clone(), _unit(v), mu.float()
    picked = []
    for j in range(n_heads):
        s = slice(j * d_head, (j + 1) * d_head)
        g = _cos(v, (W32[:, s] @ mu[s]).unsqueeze(1))[0]
        lam = elastic_net(g, rho, alpha)
        k = W32[:, s].T @ v
        if lam != 0 and k.norm() > 0:
            W32[:, s] += lam * torch.outer(v, k / k.norm())
            picked.append((j, float(g), float(lam)))
    return W32.to(W.dtype), picked


def edit_neurons(W: torch.Tensor, v: torch.Tensor, mu: torch.Tensor, rho: float, alpha: float):
    """Rank-1 edit of the selected MLP neurons (columns of down_proj). Returns (new W, number edited)."""
    W32, v, mu = W.float(), _unit(v), mu.float()
    lam = elastic_net(_cos(v, W32 * mu), rho, alpha)
    lam = lam * torch.sign(W32.T @ v)
    return (W32 + torch.outer(v, lam)).to(W.dtype), int((lam != 0).sum())


def b2_edit(w, text_cfg: dict, s_hat: torch.Tensor, means: dict, layers: list[int], rho_attn: float, rho_mlp: float, alpha: float):
    """means: {layer: {'attn': mean input of the output projection, 'mlp': mean input of down_proj}} (component_means).
    Returns (changed tensors, per-layer selection report)."""
    out, report = {}, {}
    for l in layers:
        k = writers(w.keys(), l)
        v, rep = s_hat[l - 1], {"kind": k["kind"], "heads": [], "neurons": 0}
        if rho_attn > 0:
            n, d = heads(text_cfg, k["kind"])
            new, rep["heads"] = edit_heads(w[k["attn"]], v, means[l]["attn"], n, d, rho_attn, alpha)
            if rep["heads"]:
                out[k["attn"]] = new
        if rho_mlp > 0:
            new, rep["neurons"] = edit_neurons(w[k["mlp"]], v, means[l]["mlp"], rho_mlp, alpha)
            if rep["neurons"]:
                out[k["mlp"]] = new
        report[l] = rep
    return out, report


@torch.no_grad()
def component_means(model, traces: list[dict], layers: list[int]) -> dict:
    """mu for B2: mean input of each layer's two projections at the labelled boundary tokens, 0.5 (execution mean +
    reflection/transition mean), domains weighted equally (the same pooling as steer.gated.finish). Not a direction."""
    from tt.modelutil import decoder_layers
    mods = decoder_layers(model)
    got, handles = {}, []

    def make(key):
        def pre(module, args):
            got[key] = args[0][0].detach()
        return pre

    for l in layers:
        layer = mods[l - 1]
        proj = layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj
        handles += [proj.register_forward_pre_hook(make((l, "attn"))), layer.mlp.down_proj.register_forward_pre_hook(make((l, "mlp")))]
    sums: dict = {}
    try:
        for t in traces:
            if not t["thoughts"]:
                continue
            pos = torch.tensor([len(t["prompt_ids"]) + th["e"] for th in t["thoughts"]])
            got.clear()
            model(input_ids=torch.tensor([t["prompt_ids"] + t["think_ids"]]).to(next(model.parameters()).device), use_cache=False, logits_to_keep=1)
            exe = torch.tensor([th["label"] == "execution" for th in t["thoughts"]])
            for key, x in got.items():
                h = x[pos.to(x.device)].double().cpu()
                for cls, mask in (("exec", exe), ("refl", ~exe)):
                    s, n = sums.get((t.get("domain", ""), cls, key), (0, 0))
                    sums[(t.get("domain", ""), cls, key)] = (s + h[mask].sum(0), n + int(mask.sum()))
    finally:
        for h in handles:
            h.remove()
    domains = sorted({k[0] for k in sums})
    out: dict = {}
    for l in layers:
        for part in ("attn", "mlp"):
            per = []
            for cls in ("exec", "refl"):
                ms = [sums[(d, cls, (l, part))][0] / sums[(d, cls, (l, part))][1] for d in domains if sums.get((d, cls, (l, part)), (0, 0))[1]]
                if not ms:
                    raise ValueError(f"no boundary positions of class {cls}: cannot compute mu")
                per.append(torch.stack(ms).mean(0))
            out.setdefault(l, {})[part] = ((per[0] + per[1]) / 2).float()
    return out


# ---------------- files ----------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _write_model(base: Path, out: Path, changed: dict) -> None:
    """Copy the base directory; rewrite only the shards that hold a changed tensor. config.json is copied byte for byte."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    w = Weights(base)
    if out.resolve() == base.resolve():
        raise ValueError("refusing to overwrite the base model")
    out.mkdir(parents=True, exist_ok=True)
    touched = {w.where[k] for k in changed}
    for f in base.iterdir():
        if not f.is_file() or f.name in (DIFF, MANIFEST, NOTICE):
            continue
        if f.name in touched:
            with safe_open(f, framework="pt") as h:
                meta = h.metadata()
                tensors = {k: (changed[k].contiguous() if k in changed else h.get_tensor(k)) for k in h.keys()}
            save_file(tensors, out / f.name, metadata=meta or {"format": "pt"})
        else:
            shutil.copyfile(f, out / f.name)


def save_edit(base, out, changed: dict, info: dict, directions_path, means_path=None, diff_only: bool = False,
              base_id: str = BASE_ID, revision: str = BASE_REVISION) -> dict:
    """Write the edited model (unless diff_only), the diff of changed tensors (new and old, so it can be applied or removed
    exactly), the licence, a notice of changes and a manifest with a SHA-256 of every file."""
    from safetensors.torch import save_file
    base, out = Path(base), Path(out)
    w = Weights(base)
    out.mkdir(parents=True, exist_ok=True)
    if not diff_only:
        _write_model(base, out, changed)
    diff = {}
    for k, t in changed.items():
        diff[f"new/{k}"], diff[f"old/{k}"] = t.contiguous(), w[k].contiguous()
    save_file(diff, out / DIFF, metadata={"format": "pt"})
    lic = base / "LICENSE" if (base / "LICENSE").exists() else ROOT / "configs/upstream/LICENSE"
    shutil.copyfile(lic, out / "LICENSE")
    (out / NOTICE).write_text(
        f"# Notice of changes\n\nThis is a MODIFIED version of {base_id} (revision {revision}), originally licensed under the "
        f"Apache License 2.0 (see LICENSE).\nThe following weight tensors were changed by ThinkTrim's Baked method "
        f"{info['method']}; all other files and tensors are unchanged:\n\n" + "".join(f"- {k}\n" for k in sorted(changed)), encoding="utf-8")
    man = {"base_model": base_id, "base_revision": revision, **info, "changed_tensors": sorted(changed),
           "directions_sha256": sha256(Path(directions_path)), "means_sha256": sha256(Path(means_path)) if means_path else None,
           "files": {f.name: sha256(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != MANIFEST}}
    (out / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def verify(directory) -> None:
    d = Path(directory)
    man = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
    bad = [n for n, h in man["files"].items() if not (d / n).exists() or sha256(d / n) != h]
    if bad:
        raise ValueError(f"checksum mismatch or missing file: {bad}")


def apply_diff(base, diff_path, out, revert: bool = False) -> None:
    """base + diff -> edited (or, with revert, edited + diff -> base). Refuses if the tensors found are not the expected ones."""
    from safetensors.torch import load_file
    d = load_file(str(diff_path))
    have, want = ("new/", "old/") if revert else ("old/", "new/")
    names = [k[4:] for k in d if k.startswith("new/")]
    w = Weights(base)
    for n in names:
        if not torch.equal(w[n], d[have + n]):
            raise ValueError(f"{n} in {base} is not what this diff was made from: refusing to apply")
    _write_model(Path(base), Path(out), {n: d[want + n] for n in names})


# ---------------- CLI ----------------
def parse_layers(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["b1", "b2", "apply", "revert"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--directions")
    ap.add_argument("--means")
    ap.add_argument("--diff")
    ap.add_argument("--layers", help="1-based inclusive range, e.g. 26-48")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--rho-attn", type=float, default=-1.0)
    ap.add_argument("--rho-mlp", type=float, default=-1.0)
    ap.add_argument("--embedding", action="store_true", help="B1 only: also edit the embedding matrix (off by default)")
    ap.add_argument("--diff-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    edit = a.cmd in ("b1", "b2")
    need = {"b1": ["directions", "layers", "alpha"], "b2": ["directions", "means", "layers", "alpha"], "apply": ["diff"], "revert": ["diff"]}[a.cmd]
    missing = [n for n in need if getattr(a, n) is None]
    if missing:
        ap.error(f"{a.cmd} needs: " + ", ".join("--" + n for n in missing))
    if a.dry_run:
        print(f"== Baked {a.cmd} (CPU only, no GPU cost) ==")
        print(f"base {a.base} -> {a.out}")
        if edit:
            n = len(parse_layers(a.layers))
            gb = n * (5120 * 17408 + 5120 * 6144) * 2 / 1e9
            print(f"layers {a.layers} ({n}); on the real model up to {gb:.1f} GB of tensors change; diff file up to {2 * gb:.1f} GB (new + old)")
            print("full edited copy: " + ("skipped (--diff-only)" if a.diff_only else "about 55 GB of disk"))
        return 0
    if not edit:
        apply_diff(a.base, a.diff, a.out, revert=a.cmd == "revert")
        return 0
    w = Weights(a.base)
    d = torch.load(a.directions, map_location="cpu", weights_only=True)
    layers = parse_layers(a.layers)
    if a.cmd == "b1":
        changed = b1_edit(w, d["s_hat"], layers, a.alpha, a.embedding)
        info = {"method": "B1 directional ablation", "layers": layers, "alpha": a.alpha, "embedding": a.embedding}
    else:
        means = torch.load(a.means, map_location="cpu", weights_only=True)
        cfg = json.loads((Path(a.base) / "config.json").read_text(encoding="utf-8"))
        changed, rep = b2_edit(w, cfg.get("text_config", cfg), d["s_hat"], means, layers, a.rho_attn, a.rho_mlp, a.alpha)
        info = {"method": "B2 Steer2Edit component edits", "layers": layers, "alpha": a.alpha, "rho_attn": a.rho_attn, "rho_mlp": a.rho_mlp,
                "selected": {str(l): {"kind": r["kind"], "heads": [h[0] for h in r["heads"]], "neurons": r["neurons"]} for l, r in rep.items()}}
    save_edit(a.base, a.out, changed, info, a.directions, a.means if a.cmd == "b2" else None, a.diff_only)
    print(f"changed {len(changed)} tensors -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
