import datetime as dt

from endless import jobs, scheduler
from endless.logstore import LogStore

WIN = [scheduler.Window(["mon", "tue", "wed", "thu", "fri", "sat", "sun"], "01:00", "02:00")]


def test_job_runs_only_in_windows_pauses_and_resumes(tmp_path):
    sched = scheduler.Scheduler(True, WIN)
    clock = {"t": dt.datetime(2026, 12, 7, 0, 58)}                        # two minutes before the window
    last = {"t": None}
    started = []

    def process(u):
        assert scheduler.in_window(clock["t"], WIN), "a unit started outside the window"
        started.append(u)
        clock["t"] += dt.timedelta(minutes=10)                            # each unit takes 10 simulated minutes

    cp = tmp_path / "cp.json"
    args = dict(sched=sched, units=list(range(8)), process=process, now=lambda: clock["t"], last_request=lambda: last["t"],
                on_power=lambda: True, checkpoint=cp)
    assert jobs.run_job(**args) == "paused" and started == []             # before the window: nothing runs
    clock["t"] = dt.datetime(2026, 12, 7, 1, 0)
    assert jobs.run_job(**args) == "paused" and started == list(range(6))  # 01:00..02:00 fits 6 units, then the window ends
    clock["t"] = dt.datetime(2026, 12, 7, 1, 30)
    last["t"] = clock["t"]                                                # developer is using the model
    assert jobs.run_job(**args) == "paused" and started == list(range(6))
    clock["t"] = dt.datetime(2026, 12, 8, 1, 0)                           # next night, idle again
    assert jobs.run_job(**args) == "done" and started == list(range(8))    # resumed from the checkpoint: only units 6 and 7 were left
    clock["t"] = dt.datetime(2026, 12, 9, 1, 0)
    assert jobs.run_job(**args) == "done" and started == list(range(8))   # nothing left, nothing repeated


def test_shadow_job_labels_rows():
    s = LogStore()
    ids = [s.add(q, a, 100, "balanced", "v1") for q, a in [("q1", "4"), ("q2", "5"), ("q3", "x")]]
    ref = {"q1": "4", "q2": "6", "q3": "y"}
    n = jobs.shadow_job(s, lambda q: ref[q], lambda a, b: a == b, lambda q: q != "q3", lambda q, a: a == {"q1": "4", "q2": "5"}[q])
    assert n == 3 and jobs.shadow_job(s, lambda q: "", lambda a, b: True, lambda q: False, lambda q, a: False) == 0   # already labelled
    labels = dict(s.db.execute("select question, shadow_label from log").fetchall())
    assert labels == {"q1": "good", "q2": "steered_wins", "q3": "disagreement"}


def test_rate_interactive():
    s = LogStore()
    for q in ("q1", "q2", "q3"):
        s.add(q, "a", 50, "fast", "v1")
    answers = iter(["y", "f", "n", "l", "q"])
    out = []
    assert jobs.rate_interactive(s, lambda _: next(answers), out.append) == 2
    assert [r["question"] for r in s.unrated()] == ["q3"] and any("50 thinking tokens" in o for o in out)
