"""`.patchwork/policy.yml` -- the repository's own statement of what the agent may do.

Read from the default branch of the target repo, so changing the agent's authority is a
pull request in the repo it acts on, reviewed by the people it acts for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import yaml

from patchwork.tools.registry import Policy

# Ordered least to most authority. Each level includes the ones before it.
AUTONOMY_LEVELS = ("silent", "comment", "label", "full")
WRITE_KINDS = {
    "post_comment": "comment",
    "apply_labels": "label",
    "link_duplicate": "full",
    "assign": "full",
}
DEFAULT_MAX_WRITES = 3


class PolicyError(Exception):
    """The policy file exists but cannot be trusted to mean what it says."""


@dataclass
class RepoPolicy:
    autonomy: str = "comment"
    protected_labels: tuple[str, ...] = ()
    allowed_labels: tuple[str, ...] = ()
    path_denylist: tuple[str, ...] = ()
    allow_exec: bool = False
    max_writes_per_issue: int = DEFAULT_MAX_WRITES
    source: str = "default"

    @classmethod
    def parse(cls, text: str, *, source: str = "policy.yml") -> RepoPolicy:
        """Parse a policy file. A malformed one is an error, never a silent default.

        Falling back to the built-in default would hand the agent *more* authority than
        a repo that tried to restrict it intended -- the failure has to be loud.
        """
        try:
            raw = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            raise PolicyError(f"{source} is not valid YAML: {exc}") from None
        if not isinstance(raw, dict):
            raise PolicyError(f"{source} must be a mapping, got {type(raw).__name__}")

        autonomy = str(raw.get("autonomy", "comment")).strip().lower()
        if autonomy not in AUTONOMY_LEVELS:
            raise PolicyError(
                f"{source}: autonomy {autonomy!r} is not one of {', '.join(AUTONOMY_LEVELS)}"
            )

        def string_list(key: str) -> tuple[str, ...]:
            value = raw.get(key, []) or []
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise PolicyError(f"{source}: {key} must be a list of strings")
            return tuple(v.strip() for v in value if v.strip())

        writes = raw.get("max_writes_per_issue", DEFAULT_MAX_WRITES)
        if not isinstance(writes, int) or isinstance(writes, bool) or writes < 0:
            raise PolicyError(f"{source}: max_writes_per_issue must be a non-negative integer")

        return cls(
            autonomy=autonomy,
            protected_labels=string_list("protected_labels"),
            allowed_labels=string_list("allowed_labels"),
            path_denylist=string_list("path_denylist"),
            allow_exec=bool(raw.get("allow_exec", False)),
            max_writes_per_issue=writes,
            source=source,
        )

    @property
    def authority(self) -> int:
        return AUTONOMY_LEVELS.index(self.autonomy)

    def permits(self, kind: str) -> bool:
        required = WRITE_KINDS.get(kind)
        if required is None:
            return False
        return self.authority >= AUTONOMY_LEVELS.index(required)

    def label_allowed(self, label: str) -> bool:
        lowered = label.strip().lower()
        if any(lowered == p.lower() for p in self.protected_labels):
            return False
        if self.allowed_labels:
            return any(lowered == a.lower() for a in self.allowed_labels)
        return True

    def to_tool_policy(self) -> Policy:
        """The read-side policy the tool registry enforces during a run."""
        return Policy(
            autonomy=self.autonomy,
            allow_exec=self.allow_exec,
            path_denylist=tuple(self.path_denylist),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "autonomy": self.autonomy,
            "protected_labels": list(self.protected_labels),
            "allowed_labels": list(self.allowed_labels),
            "max_writes_per_issue": self.max_writes_per_issue,
            "allow_exec": self.allow_exec,
            "source": self.source,
        }


DEFAULT_POLICY = RepoPolicy()

EXAMPLE_POLICY = """\
# .patchwork/policy.yml -- what Patchwork may do in this repository.
#
# autonomy: silent | comment | label | full
#   silent  nothing is written; every action stays a proposal for a maintainer
#   comment Patchwork may post its triage comment
#   label   ... and apply labels
#   full    ... and link duplicates and assign reviewers
#
# Patchwork never closes an issue at any level.
autonomy: comment

# Labels it must never apply, whatever it concludes.
protected_labels:
  - security
  - breaking-change

# If set, the only labels it may apply. Omit to allow any unprotected label.
allowed_labels: []

# Paths read_file must refuse, on top of the always-denied credential-shaped ones.
path_denylist:
  - "^infra/"

# Sandboxed reproduction. Off unless this repo turns it on.
allow_exec: false

# Ceiling on writes for one issue in one run.
max_writes_per_issue: 3
"""
