# Copyright (c) 2026 Jorge Carlos Urteaga Reyesvera
# SPDX-License-Identifier: Apache-2.0
"""Atomic single-process JSON persistence for auto-quotes and underwriter review queue."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class QuoteRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    query_id: str
    code: str
    authorized_by_host: bool


class ReviewRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    query_id: str
    top1_code: str
    top3_codes: list[str]
    missing_spec_question: str
    authorized_by_host: bool


def _atomic_write_json(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            delete=False,
            encoding="utf-8",
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(rows, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


class QuoteLedger:
    """Atomic local ledger storing auto-quoted catalog decisions."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[QuoteRow] = self._read()

    def _read(self) -> list[QuoteRow]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        rows = [QuoteRow.model_validate(item) for item in raw]
        if len({r.query_id for r in rows}) != len(rows):
            raise ValueError("Duplicate query_id in QuoteLedger")
        return rows

    def write(self, *, run_id: str, query_id: str, code: str, authorized_by_host: bool) -> QuoteRow:
        if any(r.query_id == query_id for r in self.rows):
            raise ValueError(f"Duplicate query_id {query_id!r} in QuoteLedger")
        row = QuoteRow(
            run_id=run_id,
            query_id=query_id,
            code=code,
            authorized_by_host=authorized_by_host,
        )
        next_rows = [*self.rows, row]
        _atomic_write_json(self.path, [r.model_dump() for r in next_rows])
        self.rows = next_rows
        return row


class ReviewQueue:
    """Atomic local queue storing rows routed to human underwriter review."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[ReviewRow] = self._read()

    def _read(self) -> list[ReviewRow]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        rows = [ReviewRow.model_validate(item) for item in raw]
        if len({r.query_id for r in rows}) != len(rows):
            raise ValueError("Duplicate query_id in ReviewQueue")
        return rows

    def write(
        self,
        *,
        run_id: str,
        query_id: str,
        top1_code: str,
        top3_codes: list[str],
        missing_spec_question: str,
        authorized_by_host: bool,
    ) -> ReviewRow:
        if any(r.query_id == query_id for r in self.rows):
            raise ValueError(f"Duplicate query_id {query_id!r} in ReviewQueue")
        row = ReviewRow(
            run_id=run_id,
            query_id=query_id,
            top1_code=top1_code,
            top3_codes=list(top3_codes),
            missing_spec_question=missing_spec_question,
            authorized_by_host=authorized_by_host,
        )
        next_rows = [*self.rows, row]
        _atomic_write_json(self.path, [r.model_dump() for r in next_rows])
        self.rows = next_rows
        return row
