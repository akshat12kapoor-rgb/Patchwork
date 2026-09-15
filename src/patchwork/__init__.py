"""Patchwork: an autonomous GitHub triage agent.

Milestone M0 covers ingestion only: a signed webhook lands exactly once, becomes a
job, and a worker leases it and opens a run. Retrieval, the tool layer and the
agent loop arrive in M2-M3; see docs/design.html.
"""

__version__ = "0.1.0"
