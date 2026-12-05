"""Local log store (S13.1): SQLite, logging can be switched off, one call deletes everything. Data never leaves the machine (R9)."""
from __future__ import annotations

import sqlite3
import time


class LogStore:
    def __init__(self, path=":memory:", enabled: bool = True):
        self.enabled = enabled
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists log(id integer primary key, ts real, question text, answer text,"
                        " think_tokens integer, preset text, pack_version text, correct integer, length_rating text, shadow_label text, thinking text)")

    def add(self, question, answer, think_tokens, preset, pack_version, thinking: str = "") -> int | None:
        if not self.enabled:
            return None
        cur = self.db.execute("insert into log(ts,question,answer,think_tokens,preset,pack_version,thinking) values(?,?,?,?,?,?,?)",
                              (time.time(), question, answer, think_tokens, preset, pack_version, thinking))
        self.db.commit()
        return cur.lastrowid

    def rate(self, row_id: int, correct: bool, length: str) -> None:
        assert length in ("too short", "fine", "too long")
        self.db.execute("update log set correct=?, length_rating=? where id=?", (int(correct), length, row_id))
        self.db.commit()

    def _rows(self, where: str, limit: int | None = None) -> list[dict]:
        cur = self.db.execute(f"select id, question, answer, think_tokens from log where {where}" + (f" limit {int(limit)}" if limit else ""))
        return [dict(zip(("id", "question", "answer", "think_tokens"), r)) for r in cur.fetchall()]

    def unrated(self, limit: int = 10) -> list[dict]:
        return self._rows("correct is null", limit)

    def rated(self, preset: str) -> list[dict]:
        cur = self.db.execute("select question, thinking, correct, length_rating from log where correct is not null and preset=? order by id", (preset,))
        return [dict(zip(("question", "thinking", "correct", "length"), r)) for r in cur.fetchall()]

    def without_shadow(self) -> list[dict]:
        return self._rows("shadow_label is null")

    def set_shadow(self, row_id: int, label: str) -> None:
        self.db.execute("update log set shadow_label=? where id=?", (label, row_id))
        self.db.commit()

    def count(self) -> int:
        return self.db.execute("select count(*) from log").fetchone()[0]

    def delete_all(self) -> None:
        self.db.execute("delete from log")
        self.db.commit()
