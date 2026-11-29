"""Prompt building and token-cap-by-truncation (S2.4).

Modes: full (default template = reasoning_effort xhigh), off (enable_thinking False),
medium / low (reasoning_effort). Facts from the chat template (29 Nov 2026): the thinking prompt ends
with "<think>\\n"; thinking-off ends with "<think>\\n\\n</think>\\n\\n"; xhigh and low add a system
sentence, medium adds none.
"""
from __future__ import annotations

from tt.common import load

END_THINK_TEXT = "\n</think>\n\n"


def template_kwargs(mode: str) -> dict:
    return {"full": {}, "off": {"enable_thinking": False},
            "medium": {"reasoning_effort": "medium"}, "low": {"reasoning_effort": "low"}}[mode]


def user_text(question: str, domain: str) -> str:
    return load("generation.json")["prompt_templates"][domain].format(question=question)


def prompt_ids(tok, question: str, domain: str, mode: str = "full") -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": user_text(question, domain)}],
                                   tokenize=False, add_generation_prompt=True, **template_kwargs(mode))
    return tok(text, add_special_tokens=False)["input_ids"]


def decode_answer(tok, ids: list[int]) -> str:
    """Answer text for the checkers. Special tokens (<|im_end|> etc.) must not leak into exact-match verifiers."""
    return tok.decode(ids, skip_special_tokens=True)


def split_response(tok, ids: list[int]):
    """(think_ids, answer_ids, think_closed). Prompt already contains <think>, so ids start inside it."""
    end = tok.convert_tokens_to_ids("</think>")
    if end in ids:
        i = ids.index(end)
        return ids[:i], ids[i + 1:], True
    return ids, [], False


def cap_prompt(tok, prompt: list[int], think: list[int], n: int) -> list[int]:
    """Token cap at n thinking tokens: prompt + first n thinking tokens + end-of-thinking marker."""
    return prompt + think[:n] + tok(END_THINK_TEXT, add_special_tokens=False)["input_ids"]
