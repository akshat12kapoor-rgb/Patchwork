"""Incremental duplicate clusters.

A new issue either joins one existing cluster or starts its own. Re-clustering the whole
corpus on every arrival would let today's issue silently rewrite last month's groupings,
so an arrival can never merge two clusters that were already separate -- that decision
belongs to a human looking at both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from patchwork.pipeline.contract import IssueFacts


def completeness(facts: IssueFacts) -> int:
    """How much of a usable report this issue actually contains.

    Used to pick the canonical member -- explicitly not comment count, which selects
    for argument rather than for a good report.
    """
    return sum(
        [
            bool(facts.frames),
            bool(facts.error_messages),
            bool(facts.repro_steps),
            bool(facts.versions),
            bool(facts.platforms or facts.runtimes),
            facts.code_blocks > 0,
        ]
    )


@dataclass
class Member:
    number: int
    created_at: str = ""
    open: bool = True
    facts: IssueFacts = field(default_factory=IssueFacts)

    @property
    def canonical_rank(self) -> tuple:
        # Open before closed, then most complete, then earliest. Negated where a larger
        # value should sort first, so plain ascending order picks the winner.
        return (0 if self.open else 1, -completeness(self.facts), self.created_at or "~")


@dataclass
class Cluster:
    id: str
    members: dict[int, Member] = field(default_factory=dict)

    @property
    def canonical(self) -> int | None:
        if not self.members:
            return None
        return min(self.members.values(), key=lambda m: m.canonical_rank).number

    @property
    def numbers(self) -> list[int]:
        return sorted(self.members)


@dataclass
class ClusterIndex:
    repo: str = ""
    clusters: dict[str, Cluster] = field(default_factory=dict)
    of_issue: dict[int, str] = field(default_factory=dict)
    _next: int = 1

    def cluster_for(self, number: int) -> Cluster | None:
        cluster_id = self.of_issue.get(number)
        return self.clusters.get(cluster_id) if cluster_id else None

    def _new_cluster(self) -> Cluster:
        cluster_id = f"C-{self._next}"
        self._next += 1
        cluster = Cluster(id=cluster_id)
        self.clusters[cluster_id] = cluster
        return cluster

    def join(self, member: Member, *, to: int | None) -> Cluster:
        """Place `member`, optionally alongside the issue numbered `to`.

        When `to` already sits in a cluster the member joins it; otherwise the two start
        a new one together. An existing cluster is never merged into another here.
        """
        existing = self.cluster_for(member.number)
        if existing is not None:
            return existing

        target = self.cluster_for(to) if to is not None else None
        if target is None:
            target = self._new_cluster()
            if to is not None and to not in self.of_issue:
                target.members[to] = Member(number=to)
                self.of_issue[to] = target.id

        target.members[member.number] = member
        self.of_issue[member.number] = target.id
        return target

    def as_map(self) -> dict[str, str]:
        """issue key -> cluster id, in the shape the ARI metric consumes."""
        prefix = f"{self.repo}#" if self.repo else ""
        return {f"{prefix}{number}": cluster_id for number, cluster_id in self.of_issue.items()}
