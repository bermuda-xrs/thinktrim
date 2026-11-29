"""S4.3 / S6.3 tests on a tiny random hybrid model (CPU). They check the code runs and the
hook semantics; they say nothing about steering quality."""
import pytest
import torch

from steer.capture import RunningMean, hidden_at
from steer.hooks import Steerer
from tt.modelutil import decoder_layers, hidden_size, layer_types, reset_state, tiny_model

START, END, B1, B2 = 10, 11, 7, 8


@pytest.fixture(scope="module", params=["lm", "cg"])
def model(request):
    """lm = text-only wrapper; cg = the real checkpoint's multimodal wrapper (language model gets inputs_embeds only)."""
    return tiny_model(n_layers=4, kind=request.param)


def vecs(model, layers):
    g = torch.Generator().manual_seed(1)
    return {l: torch.randn(hidden_size(model), generator=g) for l in layers}


def test_tiny_model_has_both_layer_types(model):
    assert set(layer_types(model)) == {"linear_attention", "full_attention"}


@pytest.mark.parametrize("mode", ["all", "gated"])
def test_gamma_zero_is_identity(model, mode):
    x = torch.randint(20, 300, (5, 9))
    ref = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False)
    with Steerer(model, vecs(model, [1, 2, 3, 4]), gamma=0.0, mode=mode, boundary_ids=[B1, B2],
                 think_start=START, think_end=END):
        out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False)
    assert torch.equal(ref, out)


def test_all_mode_changes_output_and_prompt_flag(model):
    x = torch.randint(20, 300, (2, 9))
    ref = model(input_ids=x).logits
    with Steerer(model, vecs(model, [2]), gamma=5.0, mode="all", apply_to_prompt=True):
        a = model(input_ids=x).logits
    with Steerer(model, vecs(model, [2]), gamma=5.0, mode="all", apply_to_prompt=False):
        b = model(input_ids=x).logits       # prefill, prompt not steered
    assert not torch.allclose(ref, a)
    assert torch.allclose(ref, b)


def _step_outputs(model, steerer_kwargs, prompt, steps):
    """Feed `steps` one token at a time with a cache; return layer-1 output at each step."""
    reset_state(model)
    layer1, outs = decoder_layers(model)[0], []
    cm = Steerer(model, **steerer_kwargs) if steerer_kwargs else None
    if cm:
        cm.__enter__()                      # steer hook registered first, capture hook after it
    h = layer1.register_forward_hook(lambda m, a, o: outs.append((o[0] if isinstance(o, tuple) else o).detach().clone()))
    try:
        r = model(input_ids=prompt, use_cache=True)
        for t in steps:
            r = model(input_ids=torch.tensor([[t]]), past_key_values=r.past_key_values, use_cache=True)
    finally:
        h.remove()
        if cm:
            cm.__exit__()
    return outs, cm


def test_gated_only_touches_boundary_tokens_inside_thinking(model):
    prompt = torch.tensor([[30, 31, START, 32]])           # prompt ends inside <think>
    steps = [40, B1, 41, END, B2, 42]                       # B1 inside think; B2 after </think>
    kw = dict(vectors=vecs(model, [1]), gamma=3.0, mode="gated", boundary_ids=[B1, B2],
              think_start=START, think_end=END)
    ref, _ = _step_outputs(model, None, prompt, steps)
    out, cm = _step_outputs(model, kw, prompt, steps)
    changed = [i for i in range(len(ref)) if not torch.allclose(ref[i], out[i])]
    assert changed == [2]                                   # outs[0] = prompt, outs[1+k] = step k; B1 is step index 1
    assert cm.steered_positions == 1


def test_gated_prompt_and_thinking_off_untouched(model):
    prompt = torch.tensor([[30, START, END, 31]])           # think already closed in the prompt
    kw = dict(vectors=vecs(model, [1]), gamma=3.0, mode="gated", boundary_ids=[B1], think_start=START, think_end=END)
    ref, _ = _step_outputs(model, None, prompt, [B1, 40])
    out, cm = _step_outputs(model, kw, prompt, [B1, 40])
    assert cm.steered_positions == 0 and all(torch.allclose(a, b) for a, b in zip(ref, out))


def test_per_row_gamma(model):
    x = torch.randint(20, 300, (2, 6))
    ref = model(input_ids=x).logits
    with Steerer(model, vecs(model, [2]), gamma=torch.tensor([0.0, 4.0]), mode="all"):
        o = model(input_ids=x).logits
    assert torch.allclose(ref[0], o[0], atol=1e-5) and not torch.allclose(ref[1], o[1])


def test_hidden_at_matches_hf_hidden_states_and_running_mean(model):
    x = torch.randint(20, 300, (1, 10))
    hs = model(input_ids=x, output_hidden_states=True).hidden_states
    got = hidden_at(model, x, [1, 2, 3], [4, 9])
    for i, l in enumerate([1, 2, 3]):
        assert torch.allclose(got[i], hs[l][0, [4, 9]].float(), atol=1e-5)   # l < L: raw layer output
    rm = RunningMean()
    rm.add("g", got)
    rm.add("g", got)
    assert torch.allclose(rm.mean("g"), got.mean(1), atol=1e-5) and rm.count("g") == 4


def test_steering_under_generate_counts_only_generated_positions(model):
    """Gated steering inside HF generate(): the prompt is never steered, only fed-back generated tokens are."""
    prompt = torch.tensor([[30, 31, 32, 33, 34, 35, 36, 37, START]] * 2)
    with Steerer(model, vecs(model, [1]), gamma=1.0, mode="gated", boundary_ids=list(range(20, 300)), think_start=START, think_end=END) as st:
        model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=6, do_sample=False, suppress_tokens=[2, END])
    assert 0 < st.steered_positions <= 2 * 5          # 2 rows x at most 5 fed-back tokens; a steered prompt would give > 10


def test_left_padding_does_not_change_greedy_output(model):
    """Batched generation pads on the left; with the hybrid (linear-attention) layers the result must equal the unpadded run."""
    p1, p2 = [30, 31, 32, 33, 34, 35], [40, 41, 42]
    kw = dict(max_new_tokens=6, do_sample=False, suppress_tokens=[2])
    solo = [model.generate(torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long), **kw)[0, len(p):] for p in (p1, p2)]
    ids = torch.tensor([p1, [0] * 3 + p2])
    att = torch.tensor([[1] * 6, [0] * 3 + [1] * 3])
    out = model.generate(ids, attention_mask=att, **kw)[:, 6:]
    assert torch.equal(out[0], solo[0]) and torch.equal(out[1], solo[1])
