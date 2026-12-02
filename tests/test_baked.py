"""Baked (weight-edited) variant on tiny random models with both layer types, in both wrapper classes. CPU only; proves the
edit arithmetic and file handling, nothing about reasoning length or accuracy."""
import json
import sys

import pytest
import torch

from eval import gates
from export import baked as B
from export import baked_to_gguf
from tt.modelutil import decoder_layers, hidden_size, reset_state, tiny_model

LAYERS = [2, 3, 4]               # layers 2, 3 are Gated DeltaNet, layer 4 is full attention


@pytest.fixture(params=["lm", "cg"])
def setup(request, tmp_path):
    model = tiny_model(n_layers=4, kind=request.param)
    base = tmp_path / "base"
    model.save_pretrained(base)
    g = torch.Generator().manual_seed(0)
    s_hat = torch.randn(4, hidden_size(model), generator=g)
    s_hat = s_hat / s_hat.norm(dim=-1, keepdim=True)
    torch.save({"s_hat": s_hat, "m": torch.ones(4)}, tmp_path / "gated.pt")
    return request.param, model, base, s_hat, tmp_path


def load(path, kind):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
    cls = Qwen3_5ForConditionalGeneration if kind == "cg" else Qwen3_5ForCausalLM
    return cls.from_pretrained(path, dtype=torch.float32).eval()


def write_modules(model, layers):
    for l in layers:
        layer = decoder_layers(model)[l - 1]
        yield l, (layer.linear_attn.out_proj if hasattr(layer, "linear_attn") else layer.self_attn.o_proj)
        yield l, layer.mlp.down_proj


def hidden(model, ids):
    reset_state(model)
    r = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    return torch.stack(r.hidden_states), r.logits


def tensors(directory):
    w = B.Weights(directory)
    return {k: w[k] for k in w.keys()}


@pytest.mark.parametrize("alpha", [1.0, 0.4])
def test_b1_equals_runtime_ablation_and_projects_out(setup, alpha):
    kind, model, base, s_hat, tmp = setup
    changed = B.b1_edit(B.Weights(base), s_hat, LAYERS, alpha)
    B.save_edit(base, tmp / "out", changed, {"method": "B1"}, tmp / "gated.pt")
    edited, plain = load(tmp / "out", kind), load(base, kind)
    ids = torch.randint(20, 300, (2, 11))
    # (3) every edited write has (1 - alpha) of the component of the unedited write on the same input: ~zero for alpha = 1
    dots, hs = [], []
    for l, m in write_modules(edited, LAYERS):
        hs.append(m.register_forward_hook(lambda mod, a, o, r=s_hat[l - 1]: dots.append(float((o @ r).abs().max() / o.norm(dim=-1).max()))))
    h_edit, logits_edit = hidden(edited, ids)
    for h in hs:
        h.remove()
    assert len(dots) == 2 * len(LAYERS)
    if alpha == 1.0:
        assert max(dots) < 1e-5
    # (1) same hidden states as the unedited model with a hook ablating r at every token on the same writes
    hs = [m.register_forward_hook(lambda mod, a, o, r=s_hat[l - 1]: o - alpha * (o @ r).unsqueeze(-1) * r) for l, m in write_modules(plain, LAYERS)]
    h_hook, logits_hook = hidden(plain, ids)
    for h in hs:
        h.remove()
    assert torch.allclose(h_edit, h_hook, atol=1e-4) and torch.allclose(logits_edit, logits_hook, atol=1e-4)
    assert not torch.allclose(h_edit, hidden(load(base, kind), ids)[0], atol=1e-4)           # and the edit does something


def test_alpha_zero_and_only_intended_tensors_and_round_trip(setup):
    kind, model, base, s_hat, tmp = setup
    # (2) alpha = 0: nothing changes, bit for bit
    assert B.b1_edit(B.Weights(base), s_hat, LAYERS, 0.0) == {}
    B.save_edit(base, tmp / "zero", {}, {"method": "B1"}, tmp / "gated.pt")
    a, z = tensors(base), tensors(tmp / "zero")
    assert a.keys() == z.keys() and all(torch.equal(a[k], z[k]) for k in a)
    # (4) exactly the intended tensors change
    changed = B.b1_edit(B.Weights(base), s_hat, [2, 4], 0.7)
    man = B.save_edit(base, tmp / "out", changed, {"method": "B1"}, tmp / "gated.pt")
    e = tensors(tmp / "out")
    differ = {k for k in a if not torch.equal(a[k], e[k])}
    tail = sorted(k.split("layers.")[1] for k in differ)
    assert tail == ["1.linear_attn.out_proj.weight", "1.mlp.down_proj.weight", "3.mlp.down_proj.weight", "3.self_attn.o_proj.weight"]
    assert differ == set(changed) == set(man["changed_tensors"])
    assert (tmp / "out/config.json").read_bytes() == (base / "config.json").read_bytes()
    assert (tmp / "out/LICENSE").exists() and "MODIFIED" in (tmp / "out" / B.NOTICE).read_text()
    B.verify(tmp / "out")
    # (5) base + diff == edited exactly; edited - diff == base exactly
    B.apply_diff(base, tmp / "out" / B.DIFF, tmp / "again")
    B.apply_diff(tmp / "again", tmp / "out" / B.DIFF, tmp / "back", revert=True)
    g, back = tensors(tmp / "again"), tensors(tmp / "back")
    assert all(torch.equal(g[k], e[k]) for k in a) and all(torch.equal(back[k], a[k]) for k in a)
    with pytest.raises(ValueError, match="refusing"):
        B.apply_diff(tmp / "out", tmp / "out" / B.DIFF, tmp / "twice")                       # already edited
    # (6) reloads and generates
    m = load(tmp / "out", kind)
    ids = torch.randint(20, 300, (1, 8))
    assert m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False).shape[1] > 8
    (tmp / "out/LICENSE").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        B.verify(tmp / "out")


def test_embedding_flag_is_off_by_default_and_bf16_is_kept(setup):
    kind, model, base, s_hat, tmp = setup
    w = B.Weights(base)
    assert not any("embed_tokens" in k for k in B.b1_edit(w, s_hat, LAYERS, 1.0))
    on = B.b1_edit(w, s_hat, LAYERS, 1.0, embedding=True)
    k = next(k for k in on if "embed_tokens" in k)
    assert float((on[k] @ s_hat[1]).abs().max()) < 1e-5
    assert B.ablate(torch.randn(8, 4).bfloat16(), torch.randn(8), 0.5).dtype == torch.bfloat16


def test_b2_formulae_on_small_matrices():
    v = torch.tensor([1.0, 0.0, 0.0])
    # two heads of width 2; head 0 writes along v, head 1 writes orthogonally to v
    W = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    new, picked = B.edit_heads(W, v, torch.ones(4), n_heads=2, d_head=2, rho=0.5, alpha=0.5)
    # head 0: g = 1, lambda = (1 - 0.25) / 0.25 = 3, k = unit(W0^T v) = (1, 0)  ->  W[0, 0] += 3
    assert picked == [(0, 1.0, 3.0)] and new[0, 0] == 5.0 and torch.equal(new[:, 2:], W[:, 2:]) and new[0, 1] == 0
    # neurons: columns +v, -v, orthogonal; negative mean activation flips g, and sign(w.v) enters the edit
    Wd = torch.tensor([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    new, n = B.edit_neurons(Wd, v, torch.tensor([1.0, -1.0, 1.0]), rho=0.5, alpha=0.5)
    # column 0: g = +1, lambda 3, sign +1 -> 1 + 3.  column 1: W mu = +v, g = +1, lambda 3, sign(w.v) = -1 -> -1 - 3
    assert n == 2 and new[0, 0] == 4.0 and new[0, 1] == -4.0 and torch.equal(new[:, 2], Wd[:, 2])
    assert torch.equal(B.edit_neurons(Wd, v, torch.ones(3), rho=-1.0, alpha=0.5)[0], Wd)       # rho <= 0 disables
    assert B.elastic_net(torch.tensor([0.2, -0.9]), rho=0.5, alpha=0.5).tolist() == pytest.approx([0.0, -2.6])


def _traces():
    return [{"domain": d, "prompt_ids": [30, 31, 10], "think_ids": list(range(40, 52)),
             "thoughts": [{"e": 3, "label": "execution"}, {"e": 7, "label": "reflection"}, {"e": 11, "label": "transition"}]}
            for d in ("math", "code")]


def test_b2_end_to_end_on_both_layer_types(setup):
    kind, model, base, s_hat, tmp = setup
    mu = B.component_means(load(base, kind), _traces(), LAYERS)
    assert set(mu) == set(LAYERS) and mu[2]["mlp"].shape == (128,) and mu[4]["attn"].shape == (256,) and mu[2]["attn"].shape == (64,)
    torch.save(mu, tmp / "mu.pt")
    assert B.main(["b2", "--base", str(base), "--directions", str(tmp / "gated.pt"), "--means", str(tmp / "mu.pt"), "--layers", "2-4",
                   "--rho-attn", "0.1", "--rho-mlp", "0.1", "--alpha", "0.5", "--out", str(tmp / "b2")]) == 0
    man = json.loads((tmp / "b2" / B.MANIFEST).read_text())
    assert man["selected"]["2"]["kind"] == "linear_attention" and man["selected"]["4"]["kind"] == "full_attention"
    assert man["changed_tensors"] and man["means_sha256"]
    a, e = tensors(base), tensors(tmp / "b2")
    assert {k for k in a if not torch.equal(a[k], e[k])} == set(man["changed_tensors"])
    ids = torch.randint(20, 300, (1, 8))
    load(tmp / "b2", kind).generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, do_sample=False)
    B.verify(tmp / "b2")


def test_dry_runs_and_comparison_table(capsys):
    assert B.main(["b1", "--base", "x", "--out", "y", "--directions", "d", "--layers", "26-48", "--alpha", "0.5", "--dry-run"]) == 0
    assert baked_to_gguf.main(["--model", "x", "--out", "y"]) == 0
    out = capsys.readouterr().out
    assert "Q4_K_M" in out and "diff file" in out
    rows = [{"method": m, "qid": f"q{i}", "correct": i % 2 == 0, "think_tokens": 100 * k, "finish": "stop", **({"latency_s": 2.0 * k} if k < 3 else {})}
            for k, m in ((1, "baked-B1"), (3, "full")) for i in range(6)]
    t = gates.comparison_table(rows)
    assert "| baked-B1 | 50.0" in t and "| 2.0 (6) |" in t and "not measured" in t


# ---------------- (7) llama.cpp ----------------
sys.path.insert(0, "scripts")
import llama_parity  # noqa: E402


@pytest.mark.skipif(not llama_parity.available(), reason="llama.cpp tools not downloaded to .tools/")
@pytest.mark.parametrize("kind", ["lm", "cg"])
def test_edited_tiny_model_converts_quantises_and_loads(tmp_path, kind):
    import shutil

    from tt.llama import LlamaBackend, Server
    from tt.common import ROOT
    model = tiny_model(n_layers=4, kind=kind, vocab=llama_parity.VOCAB)
    base = tmp_path / "base"
    model.save_pretrained(base)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy(ROOT / "configs/upstream" / f, base / f)
    s_hat = torch.nn.functional.normalize(torch.randn(4, hidden_size(model)), dim=-1)
    torch.save({"s_hat": s_hat}, tmp_path / "gated.pt")
    B.save_edit(base, tmp_path / "edited", B.b1_edit(B.Weights(base), s_hat, LAYERS, 1.0), {"method": "B1"}, tmp_path / "gated.pt")
    assert baked_to_gguf.main(["--model", str(tmp_path / "edited"), "--out", str(tmp_path / "gguf"), "--outtype", "f32", "--no-mtp", "--run"]) == 0
    q = tmp_path / "gguf/baked-Q4_K_M.gguf"
    assert q.stat().st_size > 0
    with Server(q, ctx=256, port=8098, threads=4) as s:
        g = LlamaBackend(s, 1).generate([llama_parity.PROMPT], {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "max_tokens": 3})
    assert len(g[0].ids) == 3
