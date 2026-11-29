"""A toy tokenizer so a 300-token tiny model can run the real code paths in tests and the rehearsal. Not a real tokenizer."""
from __future__ import annotations


class ToyTok:
    """Characters map to ids 20..299; <think> = 10, </think> = 11."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return msgs[0]["content"] + "<think>\n"

    def __call__(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text.startswith("<think>", i):
                out.append(10)
                i += 7
            elif text.startswith("</think>", i):
                out.append(11)
                i += 8
            else:
                out.append(20 + ord(text[i]) % 270)
                i += 1
        return {"input_ids": out}

    def convert_tokens_to_ids(self, t):
        return {"<think>": 10, "</think>": 11}[t]

    def decode(self, ids, skip_special_tokens=False):
        return "".join("</think>" if i == 11 else "<think>" if i == 10 else chr(33 + (i % 90)) for i in ids)
