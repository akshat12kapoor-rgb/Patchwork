"""M1: the evaluation corpus.

An agent like this can be confidently wrong in a way that reads well, so the corpus is
built before the agent it judges. Ground truth is mined from repositories that already
did the labelling work: the component label maintainers applied, and the files the
fixing PR touched.

The corpus is file-first -- JSONL plus a checksummed manifest -- rather than a set of
database tables. CI scores a frozen corpus without standing up Postgres, the diff of a
re-mine is reviewable, and a corpus can be pinned to a commit and shipped.
"""
