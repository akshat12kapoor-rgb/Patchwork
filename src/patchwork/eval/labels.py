"""Raw GitHub labels -> a component name.

Every repo names things differently ("area/upload", "component: api", "pkg/runtime"),
so a corpus that mixes repos needs one normalized routing target. A repo may declare an
explicit map; otherwise the prefix heuristic handles the common conventions.
"""

from __future__ import annotations

import re

COMPONENT_PREFIXES = (
    "area/",
    "area:",
    "area-",
    "component/",
    "component:",
    "component-",
    "pkg/",
    "package:",
    "module:",
    "module-",
    "topic:",
    "topic-",
    "scope:",
    "a:",
    "c:",
)

# Labels that describe the issue rather than the code it lives in.
NON_COMPONENT = re.compile(
    # Anchored at the start, not the whole string: real repos version and qualify these
    # ("bug V2", "feature request", "docs update"), and a lone qualified process label
    # must not be mistaken for a component.
    r"^(bug|enhancement|feature|request|question|docs?|documentation|good first issue|"
    r"help wanted|duplicate|wontfix|invalid|stale|pending|deferred|confirmed|"
    r"unconfirmed|awaiting|needs[- ]?\w*|blocked|discussion|proposal|rfc|regression|"
    r"p[0-4]|priority|severity|status|type|kind|triage|backlog|chore|refactor)\b",
    re.IGNORECASE,
)


def normalize(name: str) -> str:
    return re.sub(r"[\s_]+", "-", name.strip().lower()).strip("-")


def derive_component(
    raw_labels: list[str], label_map: dict[str, str] | None = None
) -> str | None:
    """Pick the routing target for one issue, or None if it has no component label.

    An explicit map always wins. Issues with no derivable component stay in the corpus
    -- they are still valid localization and duplicate examples -- but they are excluded
    from the routing metric rather than being scored against a guess.
    """
    label_map = {normalize(k): v for k, v in (label_map or {}).items()}

    for raw in raw_labels:
        mapped = label_map.get(normalize(raw))
        if mapped:
            return mapped

    candidates: list[str] = []
    for raw in raw_labels:
        lowered = raw.strip().lower()
        for prefix in COMPONENT_PREFIXES:
            if lowered.startswith(prefix):
                candidates.append(normalize(lowered[len(prefix):]))
                break

    if candidates:
        # Deterministic when a repo applies two area labels: shortest, then alphabetical.
        return sorted(candidates, key=lambda c: (len(c), c))[0]

    bare = [normalize(r) for r in raw_labels if not NON_COMPONENT.match(r.strip())]
    if len(bare) == 1:
        return bare[0]
    return None
