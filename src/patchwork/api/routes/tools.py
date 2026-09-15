"""HTTP transport for the tool registry.

The same handlers the model reaches over MCP (M6). This route exists so the eval
harness and internal callers exercise exactly what production runs -- if the two
transports had separate code paths, the evaluation would stop measuring the real thing.
"""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from patchwork.config import get_settings
from patchwork.db import session_scope
from patchwork.tools import Budget, Policy, ToolContext, registry

router = APIRouter(prefix="/tools", tags=["tools"])

# A tool error is a result, not a transport failure: the model is meant to read it and
# correct itself. Only an unroutable call is an HTTP error.
STATUS_FOR_ERROR = {
    "not_found": 404,
    "permission_denied": 403,
    "invalid_input": 422,
    "budget_exhausted": 429,
    "retryable": 503,
}


class ToolCallRequest(BaseModel):
    snapshot_id: int = Field(ge=1)
    args: dict[str, Any] = Field(default_factory=dict)
    max_tool_calls: int | None = Field(default=None, ge=1)
    checkout_root: str | None = None


@router.get("")
def list_tools() -> dict:
    return {"tools": registry.catalog()}


@router.post("/{name}")
def call_tool(name: str, request: ToolCallRequest) -> dict:
    settings = get_settings()
    root = Path(request.checkout_root) if request.checkout_root else None

    with session_scope() as session:
        ctx = ToolContext(
            session=session,
            snapshot_id=request.snapshot_id,
            root=root,
            policy=Policy(),
            budget=Budget(max_tool_calls=request.max_tool_calls or settings.max_tool_calls),
        )
        result = registry.call(name, request.args, ctx)

    payload = {
        "tool": result.name,
        "ok": result.ok,
        "duration_ms": result.duration_ms,
        "output": result.output,
        "error": result.error,
    }
    if not result.ok and result.error and result.error.get("error_class") == "not_found":
        # An unknown tool name is the one failure the caller cannot act on.
        if name not in {t["name"] for t in registry.catalog()}:
            raise HTTPException(status_code=404, detail=payload)
    return payload
