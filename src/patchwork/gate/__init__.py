"""M5: the action gate.

Nothing reaches GitHub from inside the agent loop. The pipeline appends proposed
actions; the gate applies the repository's own policy afterwards, once the report has
validated, and only then writes. The repo owner sets the agent's authority, in the repo,
under review.
"""
