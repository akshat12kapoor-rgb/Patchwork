"""Recorded tool calls, replayed.

A run is only as replayable as its record. Because the agent can affect the world only
through typed tool calls, recording those calls records the entire run -- so a cassette
plus a fixed model is a deterministic re-run with no database, no index and no network.

That is what lets CI isolate a prompt or pipeline change from index drift: if cassette
and live results diverge, the retrieval layer changed, not the thing under test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from patchwork.tools.registry import ErrorClass, ToolResult

CASSETTE_FORMAT = 1


def call_key(name: str, args: dict[str, Any]) -> str:
    """Stable identity for a call: the tool and its arguments, canonically ordered."""
    return name + "\u0000" + json.dumps(args, sort_keys=True, default=str)


@dataclass
class Cassette:
    name: str = ""
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def record(
        self, name: str, args: dict[str, Any], result: ToolResult | dict[str, Any]
    ) -> None:
        key = call_key(name, args)
        payload = (
            {"output": result.output, "error": result.error, "duration_ms": result.duration_ms}
            if isinstance(result, ToolResult)
            else result
        )
        if key not in self.entries:
            self.order.append(key)
        self.entries[key] = {"name": name, "args": args, **payload}

    @classmethod
    def from_run(cls, session: Session, run_id: int, *, name: str = "") -> Cassette:
        """Build a cassette from the tool_calls a live run already recorded."""
        cassette = cls(name=name or f"run-{run_id}")
        rows = session.execute(
            text(
                "SELECT name, args, result, error_class, error_message, duration_ms "
                "FROM tool_calls WHERE run_id = :r ORDER BY id"
            ),
            {"r": run_id},
        ).all()
        for row in rows:
            error = (
                {"error_class": row.error_class, "message": row.error_message}
                if row.error_class
                else None
            )
            cassette.record(
                row.name,
                row.args or {},
                {"output": row.result, "error": error, "duration_ms": row.duration_ms or 0},
            )
        return cassette

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": CASSETTE_FORMAT,
            "name": self.name,
            "calls": [self.entries[key] for key in self.order],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Cassette:
        if raw.get("format") != CASSETTE_FORMAT:
            raise ValueError(
                f"cassette format {raw.get('format')} != reader format {CASSETTE_FORMAT}"
            )
        cassette = cls(name=raw.get("name", ""))
        for entry in raw.get("calls", []):
            cassette.record(
                entry["name"],
                entry.get("args", {}),
                {
                    "output": entry.get("output"),
                    "error": entry.get("error"),
                    "duration_ms": entry.get("duration_ms", 0),
                },
            )
        return cassette

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> Cassette:
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class CassetteRegistry:
    """Stands in for the tool registry, answering only from the recording.

    A call the cassette does not hold is a loud failure, not an empty result. Silently
    returning nothing would let a pipeline change that asks different questions still
    pass CI, measuring the cassette instead of the code.
    """

    cassette: Cassette
    misses: list[str] = field(default_factory=list)
    strict: bool = True

    def catalog(self) -> list[dict[str, Any]]:
        names = sorted({entry["name"] for entry in self.cassette.entries.values()})
        return [{"name": name, "description": "replayed from cassette"} for name in names]

    def call(self, name: str, args: dict[str, Any], ctx) -> ToolResult:
        key = call_key(name, args)
        entry = self.cassette.entries.get(key)
        if entry is None:
            self.misses.append(key)
            message = (
                f"{name} was called with arguments this cassette does not hold; "
                "re-record it against the live index"
            )
            if self.strict:
                return ToolResult(
                    name=name,
                    ok=False,
                    error={"error_class": str(ErrorClass.not_found), "message": message},
                )
            return ToolResult(name=name, ok=False, error={"message": message})

        ctx.budget.spend()
        return ToolResult(
            name=name,
            ok=entry.get("error") is None,
            output=entry.get("output"),
            error=entry.get("error"),
            duration_ms=entry.get("duration_ms", 0),
        )
