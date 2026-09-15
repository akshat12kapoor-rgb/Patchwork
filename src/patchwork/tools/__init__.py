"""The tool layer.

Importing this package registers every tool, so a caller that has the registry has the
catalog -- there is no second place where tools are listed and no way for the MCP
transport and the HTTP transport to disagree about what exists.
"""

from patchwork.tools import repo as _repo  # noqa: F401 - registration side effect
from patchwork.tools.registry import (
    Budget,
    ErrorClass,
    Policy,
    SideEffect,
    ToolContext,
    ToolError,
    ToolResult,
    ToolSpec,
    registry,
)

__all__ = [
    "Budget",
    "ErrorClass",
    "Policy",
    "SideEffect",
    "ToolContext",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "registry",
]
