"""The staged triage pipeline (S1-S5).

Five bounded stages rather than one open-ended loop. The agent still chooses its own
tool calls within a stage, but the stages have fixed contracts, so each one can be
evaluated, cached and replayed on its own. An unbounded ReAct loop over ten tools is
easy to demo and impossible to regression-test.
"""
