# Patchwork

An autonomous GitHub triage agent. It ingests issues, searches the repository, reads
the code, groups duplicates, and produces a reproducible bug summary that cites real
file spans at a pinned commit.

The full system design is in [`docs/design.html`](docs/design.html) — open it in a
browser. Section numbers referenced in code comments (`§05`, `S3`, `M2`) point there.

## Status: M0 – M6

M0 is the ingestion floor. What works today:

- GitHub webhook endpoint with HMAC-SHA256 verification and constant-time comparison
- Exactly-once delivery handling, keyed on `X-GitHub-Delivery`
- Event → job planning, with rapid edits and comments coalescing onto one run per issue
- A Postgres job queue using `FOR UPDATE SKIP LOCKED`, leases, jittered backoff, and
  lease reaping for workers that die mid-run
- The run log (`runs` / `steps` / `tool_calls` / `actions`) with idempotent write
  proposals
- A worker that leases jobs and opens runs

**M1 — the scoreboard.** `patchwork-eval` mines gold labels out of repositories that
already did the labelling work, samples a corpus, freezes it, and scores predictions
against the release gates:

```bash
patchwork-eval mine  --repo pydantic/pydantic --out corpora/v1   # needs GITHUB_TOKEN
patchwork-eval build --corpus corpora/v1 --target 300 --co-fixed
patchwork-eval freeze --corpus corpora/v1 --name m1-v1
patchwork-eval score --corpus corpora/v1 --predictions runs/latest.json
```

Three gold signals, none of them hand-labelled: the component label maintainers
applied, the files the fixing PR touched (mined from `Fixes #n`), and duplicate marks
from issue timelines. `score` exits non-zero when a release gate fails.

The corpus is file-first — JSONL plus a checksummed manifest pinned to a commit —
rather than database tables, so CI scores a frozen corpus without Postgres and a
re-mine produces a reviewable diff.

**M2 — the index and the first three tools.** A checkout at a pinned commit becomes a
snapshot: tree-sitter symbols, symbol-bounded chunks, a Postgres text index over split
identifiers, and pgvector embeddings. Hybrid search fuses the layers by rank.

```bash
python -c "from patchwork.index.store import build_index; ..."   # or the worker, at M3
curl -X POST localhost:8000/tools/search_code \
  -d '{"snapshot_id":3,"args":{"query":"validate_call keyword named self"}}'
```

`search_code`, `read_file` and `get_symbol` sit behind one registry with Pydantic
models on both ends, a required scope, a side-effect class and a retry classification.
The registry is exposed over HTTP now and over MCP at M6 — same handlers, so the eval
harness exercises exactly what production runs.

Measured on a token-limited pydantic corpus (11 issues with fix-PR file labels,
snapshot `f543f06749b5`, 744 files / 13,631 chunks):

| configuration | R@1 | R@5 | R@10 | R@20 | MRR |
| --- | --- | --- | --- | --- | --- |
| random baseline | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| semantic only (hashing) | 0.091 | 0.242 | 0.272 | 0.283 | 0.198 |
| lexical only | 0.091 | 0.485 | 0.610 | 0.651 | 0.264 |
| lexical + semantic | 0.091 | 0.485 | 0.640 | 0.651 | 0.274 |
| + literal (guarded) | 0.091 | 0.394 | 0.557 | 0.689 | 0.249 |
| + path/symbol seeds (full) | **0.182** | 0.394 | 0.557 | **0.689** | **0.321** |

Below the 0.65 recall@5 gate. Read this as a dev number, not a result: n = 11, so one
issue moves recall by 0.09, and the fusion weights were chosen while looking at these
same issues. The default embedder is a deterministic hashing baseline, not a language
model — the vector layer's plumbing is real, its semantics are not.

**M3 — the triage pipeline.** Five bounded stages, each checkpointed to the run log:

| | Stage | Tool calls |
| --- | --- | --- |
| S1 | Normalize — issue text to `IssueFacts`, including what's *missing* | 0 |
| S2 | Recall duplicates — blocking only; M4 scores them | 0 |
| S3 | Localize — frames, then error strings, then paraphrase | ≤ 24 |
| S4 | Synthesize — the `TriageReport` | 0 |
| S5 | Verify — re-read every citation, drop what fails | 1/citation |

The output schema is the product: a `Claim` requires at least one `Evidence`, and an
`Evidence` requires a path, a span and a quoted excerpt that S5 re-reads from the
snapshot. An uncited claim is unrepresentable, not merely discouraged.

Two synthesizers behind one protocol. `DeterministicSynthesizer` builds the report from
retrieved evidence with no model; `ModelSynthesizer` asks Claude (`claude-opus-5`,
adaptive thinking, structured outputs). S5 verifies both identically — grounding is
enforced by the pipeline, not trusted to whatever wrote the claims.

```bash
python scripts/triage_eval.py --snapshot 3 --corpus corpora/pydantic-sample \
  --root /tmp/pydantic --out runs/m3.json --loo
patchwork-eval score --corpus corpora/pydantic-sample --predictions runs/m3.json
```

On the pydantic sample, rules-only (no model), leave-one-out routing:

| metric | value | gate |
| --- | --- | --- |
| grounding.rate | **1.00** | PASS (hard block) |
| routing.macro_f1 / top3 | 0.222 / 0.500 | FAIL — n=4 labelled issues |
| localization.recall_at_5 | 0.356 | FAIL vs 0.65 |
| cost p95 | 14 calls / 0.63 s | PASS |

Grounding clears its hard block, and that is the gate M3 exists to prove. Read the 1.00
precisely: the rule-based synthesizer cites only text it just read, so it *should*
ground perfectly — what the number demonstrates is that the verification stage runs
end-to-end. A test that injects a fabricated citation is what shows the check bites:
the claim is dropped, grounding falls to 0.00, and the comment says it found nothing.

Localization is measured here on what the report *cites* (capped at 5 spans), not on
what retrieval returned, so it sits below M2's raw 0.394 by construction.

**M4 — the duplicate funnel.** Recall-first blocking, then a precision-first scorer:
logistic regression over seven signals, class-weighted, fully deterministic, with
inspectable coefficients so "why were these linked" has an answer a maintainer can
check. The trace fingerprint dominates — two tracebacks through the same function are
evidence in a way two issues using the same nouns are not.

```bash
python scripts/dedup_fit.py --corpus corpora/v1 --out corpora/v1/dedup-model.json
```

The operating point is chosen on dev, then reported on test. Thresholds are asymmetric
on purpose: the gate is fixed by what a false merge costs a maintainer, and recall is
whatever is left over.

Corpus `corpora/v1`: 3 repos, 706 issues mined, 355 sampled, **49 duplicate pairs and
146 hard negatives**. Measured on the held-out test split at the dev-chosen threshold
of 0.6992:

| metric | value | gate |
| --- | --- | --- |
| dedup.precision | **0.762** | **FAIL** — hard block at 0.95 |
| dedup.recall | 0.327 | target 0.60 |
| dedup.ari | 0.437 | target 0.55 |

**The precision gate is not met, and CI is red because of it.** That is the system
working: the gate exists so this number cannot be talked past. The diagnosis is
specific, and visible in the fitted coefficients:

```
title_trigram          +1.2526
version_disjoint       -0.6947
fingerprint_exact      +0.4791
body_cosine            +0.4407
frame_jaccard          +0.1538
error_similarity       +0.0055
localization_overlap   +0.0000
```

The design leans hardest on the trace fingerprint, but real duplicate pairs rarely
carry tracebacks in *both* members, so `title_trigram` dominates — and the hard
negatives are generated from lexical title and body overlap, which is the same signal.
The scorer is being asked to beat adversarial negatives using only the feature they
were built to defeat. `localization_overlap` is flat zero because computing it means
indexing all three repos and localizing every issue; that is the identified next step,
and it is the one signal in the set that is independent of wording.

**M5 — the action gate.** Nothing reaches GitHub from inside the agent loop. The
pipeline proposes; the gate applies `.patchwork/policy.yml` from the target repo
afterwards — autonomy level, protected labels, per-issue write ceiling — and only then
writes. GitHub has no idempotency header, so every comment carries a marker derived from
its idempotency key and the writer looks for that marker before posting: a retry after a
lost response finds its own first attempt instead of double-posting on someone's issue.

**M6 — two transports and a CI that runs the gates.** The MCP server registers the same
`ToolSpec` objects the HTTP route serves, with schemas derived from the same Pydantic
models; a test asserts the two tool lists are identical, because if they diverge the
evaluation stops measuring what the model actually reaches. Cassettes record a run's
tool calls and replay it with no database, no index and no network — a call the cassette
does not hold is a loud failure, not an empty result.

```bash
patchwork-mcp                      # stdio transport
pytest -m "not db"                 # what CI runs on every push
```

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env          # set PATCHWORK_GITHUB_WEBHOOK_SECRET
docker compose up -d db       # Postgres on localhost:5433
.venv/bin/alembic upgrade head
```

Run the two processes:

```bash
.venv/bin/patchwork-api
```

```bash
.venv/bin/patchwork-worker
```

Then send yourself a signed event:

```bash
.venv/bin/python scripts/send_webhook.py issues.opened
```

The host port is 5433, not 5432, so Patchwork's database does not collide with another
project's Postgres. Override it with `PATCHWORK_DB_PORT`.

If `ModuleNotFoundError: No module named 'patchwork'` survives an editable install,
some endpoint-security tooling on macOS blocks the interpreter from reading pip's
`__editable__*.pth`. `export PYTHONPATH=$PWD/src` gets you moving; pytest already
sets it via `pythonpath` in `pyproject.toml`.

## Tests

```bash
.venv/bin/pytest
```

Tests that need a database are marked `db` and skip when none is reachable; the rest
(signature verification, event planning, webhook rejection paths) run anywhere. The
suite uses a separate `patchwork_test` database:

```bash
docker compose exec db createdb -U patchwork patchwork_test
```

## Layout

```
src/patchwork/
  config.py          settings, run budgets, queue tuning
  db.py              engine, sessionmaker, session_scope
  models.py          the whole M0 schema
  ingest/
    signature.py     HMAC verification
    events.py        webhook event -> planned job
  jobs/queue.py      enqueue, lease, complete, fail, reap
  runs/recorder.py   run log writes, idempotency keys
  index/
    languages.py     per-language symbol node types
    symbols.py       tree-sitter parse -> symbols with line spans
    chunks.py        symbol-bounded chunking
    text.py          identifier splitting, stack-frame extraction
    query.py         issue text -> a query worth running
    embed.py         Embedder protocol; hashing baseline
    store.py         walk a checkout, write a snapshot
    search.py        lexical / literal / semantic / symbol + weighted RRF
    localize.py      issue -> ranked files (the deterministic half of S3)
  tools/
    registry.py      typed IO, scopes, budgets, error classes
    repo.py          search_code, read_file, get_symbol
  dedup/
    features.py      the five signals, none touching gold labels
    scorer.py        class-weighted logistic regression, deterministic
    cluster.py       incremental union-find, canonical selection
    funnel.py        blocking -> scoring -> clustering
  gate/
    policy.py        .patchwork/policy.yml
    apply.py         policy in, writes out, replayable
  github/
    writes.py        exactly-once comments via an idempotency marker
  mcp/
    server.py        the registry's second transport
  cassette.py        record a run's tool calls, replay it offline
  pipeline/
    contract.py      TriageReport; evidence-or-it-didn't-happen
    facts.py         S1 normalize (deterministic)
    duplicates.py    S2 blocking
    run.py           S3 localize + orchestration, checkpointed
    synthesize.py    S4, rule-based and model-backed
    verify.py        S5 grounding check
    routing.py       cited files -> component, fitted on dev
    render.py        the triage comment
  eval/
    github.py        read-only GitHub client, HTTP or recorded fixtures
    mine.py          issue -> component, fix files, duplicate marks
    labels.py        raw repo labels -> one component name
    negatives.py     the most confusable non-duplicate pairs
    sample.py        stratified sampling and dev/test splits
    corpus.py        JSONL records, manifest, checksums
    metrics.py       the scoreboard and the release gates
    cli.py           patchwork-eval
  api/               FastAPI app, /healthz, /webhooks/github
  worker/main.py     lease loop and job handlers
migrations/          Alembic
docs/design.html     system design
```

## Design invariants worth not breaking

- **The API never calls a model.** It verifies, records, enqueues, and returns 202
  inside GitHub's ten-second delivery budget.
- **The worker reaches the world only through typed tools.** That constraint is what
  makes runs replayable from the recorded `tool_calls`.
- **No write is retryable without an idempotency key.** A retried `post_comment` after
  a timeout on a request that in fact succeeded must not double-post on someone's issue.
- **Nothing auto-closes.** Duplicate verdicts propose and link.
- **A doubtful duplicate pair is excluded, never inverted.** Labelling an ambiguous
  pair a hard negative caps the precision gate at a number no scorer can honestly beat.
- **The corpus keeps sparse issues.** Those are the ones triage is for; a corpus of
  well-written reports flatters every metric.
- **A dimension with no predictions is missing, not zero.** Scoring an unattempted
  dimension manufactures a number and dresses it as a measurement.
- **A retrieval layer that fires on everything is worse than one that never fires.**
  Fusion trusts rank 1; a non-discriminative match there outranks every real result.
- **Grounding is enforced by the pipeline, never trusted to the writer.** S5 re-reads
  every citation whether a model or a rule produced it.
- **Comment bodies are rendered from the validated report, never from issue text.**
  `@`-mentions in quoted material are defused; otherwise the agent is a mass-ping tool.
- **A malformed policy file is an error, not a default.** Falling back would hand the
  agent more authority than a repo that tried to restrict it intended.
- **One arrival never merges two existing clusters.** Re-clustering on arrival lets
  today's issue silently rewrite last month's groupings.
- **A cassette miss fails loudly.** Returning nothing would let a pipeline that asks
  different questions still pass CI, measuring the cassette instead of the code.

## License

The code is released under the [MIT License](LICENSE). The GitHub issue text in `corpora/`
belongs to its original authors and is not covered by it.
