"""One registry, typed in and out.

Every repository action is an explicit tool with a Pydantic input model, a Pydantic
output model, a required scope, a side-effect class and a retry classification. The
registry is registered once and exposed twice -- as an MCP server for the model (M6),
and as POST /tools/{name} for the eval harness and internal callers. Same handler, same
validation, same permission check on both paths: if they diverged, the evaluation would
stop measuring the thing that runs in production.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session


class ErrorClass(StrEnum):
    """How a caller should react -- the whole point of classifying failures.

    The framework retries only `retryable`. `invalid_input` goes back to the model with
    the constraint that was violated, because retrying the same arguments cannot help
    and only the caller can fix them.
    """

    retryable = "retryable"
    invalid_input = "invalid_input"
    permission_denied = "permission_denied"
    not_found = "not_found"
    # Not in the original four: a run that has spent its budget is terminal like a
    # permission failure but means something different, and labelling it as one would
    # tell the model it lacks access it actually has.
    budget_exhausted = "budget_exhausted"


class SideEffect(StrEnum):
    read = "read"
    write = "write"
    exec = "exec"


class ToolError(Exception):
    def __init__(self, error_class: ErrorClass, message: str, **detail: Any) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.message = message
        self.detail = detail

    def as_dict(self) -> dict[str, Any]:
        return {"error_class": str(self.error_class), "message": self.message, **self.detail}


# Files whose contents must never reach a model's context, whatever the repo policy says.
SECRET_PATHS = re.compile(
    r"(^|/)\.env(\.|$)|(^|/)secrets?/|(^|/)\.aws/|(^|/)\.ssh/|"
    r"\.(pem|key|p12|pfx|keystore)$|(^|/)(id_rsa|id_ed25519|credentials)$",
    re.IGNORECASE,
)


@dataclass
class Policy:
    """What this repo lets the agent do. Mirrors .patchwork/policy.yml (§05)."""

    autonomy: str = "comment"
    allow_exec: bool = False
    path_denylist: tuple[str, ...] = ()

    def check_path(self, path: str) -> None:
        if SECRET_PATHS.search(path):
            raise ToolError(
                ErrorClass.permission_denied,
                f"{path} is excluded: credential-shaped paths are never read",
                path=path,
            )
        for pattern in self.path_denylist:
            if re.search(pattern, path):
                raise ToolError(
                    ErrorClass.permission_denied,
                    f"{path} is excluded by this repository's policy",
                    path=path,
                )


@dataclass
class Budget:
    max_tool_calls: int = 40
    used: int = 0
    # Set when a stage declined to start work because too little budget was left.
    # Inferring this from `remaining == 0` under-reports it: a stage that stopped short
    # of its reserve leaves budget unspent and would look like a complete run.
    starved: bool = False

    def stop_at(self, floor: int) -> bool:
        """True when fewer than `floor` calls remain, recording that this happened."""
        if self.remaining <= floor:
            self.starved = True
            return True
        return False

    def spend(self) -> None:
        if self.used >= self.max_tool_calls:
            raise ToolError(
                ErrorClass.budget_exhausted,
                f"this run has used its {self.max_tool_calls} tool calls",
                max_tool_calls=self.max_tool_calls,
            )
        self.used += 1

    @property
    def remaining(self) -> int:
        return max(0, self.max_tool_calls - self.used)


@dataclass
class ToolContext:
    session: Session
    snapshot_id: int
    root: Path | None = None
    policy: Policy = field(default_factory=Policy)
    budget: Budget = field(default_factory=Budget)
    run_id: int | None = None
    scopes: frozenset[str] = frozenset({"repo:read"})
    # A stand-in for the live registry: a recorded cassette (M6) replays through the
    # same call sites, so determinism costs the pipeline no special-casing.
    registry: Any | None = None

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Route a call through this context's registry, live or recorded."""
        return (self.registry or registry).call(name, args, self)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[ToolContext, BaseModel], BaseModel]
    side_effect: SideEffect = SideEffect.read
    scope: str = "repo:read"


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    duration_ms: int = 0


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(
                ErrorClass.not_found, f"no tool named {name!r}", available=sorted(self._tools)
            ) from None

    def specs(self) -> list[ToolSpec]:
        return sorted(self._tools.values(), key=lambda s: s.name)

    def catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "side_effect": str(spec.side_effect),
                "scope": spec.scope,
                "input_schema": spec.input_model.model_json_schema(),
            }
            for spec in sorted(self._tools.values(), key=lambda s: s.name)
        ]

    def call(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        started = time.perf_counter()

        def finish(ok: bool, **kw: Any) -> ToolResult:
            return ToolResult(
                name=name,
                ok=ok,
                duration_ms=int((time.perf_counter() - started) * 1000),
                **kw,
            )

        try:
            spec = self.get(name)

            if spec.scope not in ctx.scopes:
                raise ToolError(
                    ErrorClass.permission_denied,
                    f"{name} requires the {spec.scope} scope",
                    required_scope=spec.scope,
                )
            if spec.side_effect is SideEffect.exec and not ctx.policy.allow_exec:
                raise ToolError(
                    ErrorClass.permission_denied,
                    f"{name} executes code and this repository has not enabled it",
                )

            try:
                parsed = spec.input_model.model_validate(args)
            except ValidationError as exc:
                # Handed back to the model with the constraint it violated -- the
                # framework retrying identical arguments could not possibly help.
                raise ToolError(
                    ErrorClass.invalid_input,
                    f"{name} rejected its arguments",
                    violations=[
                        {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]}
                        for e in exc.errors()
                    ],
                ) from None

            ctx.budget.spend()
            output = spec.handler(ctx, parsed)
            return finish(True, output=output.model_dump())

        except ToolError as exc:
            return finish(False, error=exc.as_dict())
        except Exception as exc:  # noqa: BLE001 - unexpected failures are retryable
            return finish(
                False,
                error={
                    "error_class": str(ErrorClass.retryable),
                    "message": f"{type(exc).__name__}: {exc}",
                },
            )


registry = Registry()
