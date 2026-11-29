"""Endless scheduler (S13.4, Section 5.3): run(t) = enabled AND in_window(t) AND (idle(t) OR NOT require_idle) AND on_power(t).
No windows configured => nothing ever runs. Call `tick` at least every few seconds so a returning developer pauses the job fast."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


@dataclass
class Window:
    days: list
    start: str          # "HH:MM", local time
    end: str            # "HH:MM"; end < start means the window crosses midnight


@dataclass
class Rules:
    require_idle: bool = True
    idle_minutes: int = 10
    require_ac_power: bool = True
    catch_up_missed: bool = False
    apply_updates_in_window_only: bool = True


def _t(s: str) -> dt.time:
    h, m = s.split(":")
    return dt.time(int(h), int(m))


def in_window(now: dt.datetime, windows: list[Window]) -> bool:
    day, prev = DAYS[now.weekday()], DAYS[(now.weekday() - 1) % 7]
    t = now.time()
    for w in windows:
        s, e = _t(w.start), _t(w.end)
        if s < e and day in w.days and s <= t < e:
            return True
        if s > e and ((day in w.days and t >= s) or (prev in w.days and t < e)):
            return True
    return False


def run_allowed(now: dt.datetime, enabled: bool, windows: list[Window], last_request: dt.datetime | None,
                on_power: bool, rules: Rules = Rules()) -> bool:
    idle = last_request is None or (now - last_request) >= dt.timedelta(minutes=rules.idle_minutes)
    return (enabled and in_window(now, windows) and (idle or not rules.require_idle)
            and (on_power or not rules.require_ac_power))


@dataclass
class Scheduler:
    enabled: bool = False
    windows: list = field(default_factory=list)
    rules: Rules = field(default_factory=Rules)
    running: bool = False

    def tick(self, now: dt.datetime, last_request: dt.datetime | None, on_power: bool) -> str:
        """Returns 'run' (start or continue), or 'pause' (checkpoint and give the GPU back)."""
        ok = run_allowed(now, self.enabled, self.windows, last_request, on_power, self.rules)
        self.running = ok
        return "run" if ok else "pause"

    def status(self, now: dt.datetime, last_request: dt.datetime | None, on_power: bool) -> str:
        if not self.enabled or not self.windows:
            return "Off: no schedule set" if self.enabled else "Off"
        if self.running:
            return "Running"
        if in_window(now, self.windows):
            return "Paused: you're using the model" if not run_allowed(now, True, self.windows, last_request, on_power, self.rules) else "Waiting"
        return "Waiting for the next window"
