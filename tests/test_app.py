"""Desktop app logic without a model: prompts, the thinking-limit flow with a fake engine, progress counting, and the window itself."""
import sys
import tkinter as tk

import pytest

sys.path.insert(0, "app")
import thinktrim_app as A  # noqa: E402


def test_prompts_and_split():
    assert A.prompt_for(" 2+2? ", True).endswith("<think>\n") and "\\boxed{}" in A.prompt_for("q", True)
    assert A.prompt_for("q", False).endswith("<think>\n\n</think>\n\n")
    assert A.split_thinking("a </think> b") == ("a", "b", True) and A.split_thinking("a") == ("a", "", False)


class Fake(A.Engine):
    def __init__(self, replies):
        super().__init__()
        self.replies, self.calls = list(replies), []

    def stream(self, prompt, n, stop, on_text):
        self.calls.append((prompt, n, stop))
        return self.replies.pop(0)


def test_thinking_modes():
    ask = lambda e, mode: e.ask("q", mode, 256, lambda *a: None)
    e = Fake([("think", 10, "word"), ("42", 2, "eos")])
    r = ask(e, "limited")
    assert r["answer"] == "42" and r["think_tokens"] == 10 and e.calls[0][1] == 256 and e.calls[1][0].endswith("think\n</think>\n\n")
    e = Fake([("long", 256, "limit"), ("7", 1, "eos")])               # the limit was reached: end the thinking and ask for the answer
    assert ask(e, "limited")["answer"] == "7"
    e = Fake([("forever", 4096, "limit")])                            # full thinking that runs out of room has no answer
    r = ask(e, "full")
    assert r["cut"] and r["answer"] == "" and len(e.calls) == 1
    r = ask(Fake([("5", 1, "eos")]), "off")
    assert r["answer"] == "5" and r["think_tokens"] == 0
    e = Fake([("half", 3, "stopped")])
    assert ask(e, "full")["stopped"] and len(e.calls) == 1


def test_progress_counts(tmp_path):
    (tmp_path / "llama").mkdir()
    (tmp_path / "llama/test.jsonl").write_text("{}\n{}\n")
    got = {n: (k, t) for n, k, t in A.experiment_progress(tmp_path)}
    assert got["Testing the weight edit"] == (2, 90) and got["Timing"] == (0, 24)


def test_packaged_app_never_guesses_a_folder_to_execute_from(tmp_path):
    assert A.developer_folder(["ThinkTrim.exe"], {}, True, tmp_path) is None
    assert A.developer_folder(["ThinkTrim.exe", "--home", "D:/dev"], {}, True, tmp_path) == A.Path("D:/dev")
    assert A.developer_folder(["ThinkTrim.exe"], {"THINKTRIM_HOME": "E:/x"}, True, tmp_path) == A.Path("E:/x")
    assert A.developer_folder(["app.py"], {}, False, tmp_path) == tmp_path


def test_window_builds():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    app = A.App(root)
    root.update()
    assert "Ask" in app.pages and "About" in app.pages and app.root.title() == "ThinkTrim"
    app.finished("q", "off", {"thinking": "", "answer": "42", "think_tokens": 0, "seconds": 1.0, "stopped": False, "cut": False})
    assert "No thinking" in app.table.get("1.0", "end")
    app.close()
