# Agent & Next-Gen Model Entry

This file exists for coding agents and future stronger models entering YoYo (`training_code/`).
It does not define a second training contract; mutable run state lives in WebTrainer and receipts.

## Cold-Start Reading Order

1. [`ARCHITECTURE_V2.md`](ARCHITECTURE_V2.md) — layered boundaries, pure-part invariants, and active next-gen roadmap.
2. [`docs/BUILDING.md`](docs/BUILDING.md) — chronological design rationale ("why", not "what") and known boundaries.
3. [`CONTRIBUTING_V2.md`](CONTRIBUTING_V2.md) — AST/line/complexity/doc budgets and ADR trigger rules.
4. [`USAGE.md`](USAGE.md) & [`docs/README.md`](docs/README.md) — `mmtrain` CLI, qualification ladder, model cards, and sourcing SOP.

## Non-Negotiable Red Lines

- Neutral core (`config`, `interfaces`, `registry`, `engine`, `compose`) must never import `torch` at module top level.
- `algorithms/` contains pure math losses and must never import `models/`; `models/` adapters must never cross-import without an ADR.
- Keep a single `argparse` boundary (`mmtrain` CLI); zero machine-private home paths in code or docs.
- Never copy 50-token prose blocks across docs (`check_docs.py` enforces `MAX_TOTAL_LINES = 2300` and zero duplicate windows), and keep [`README.md`](README.md) synced with `tests/v2/test_site_display_sync.py`.

## Mandatory Gates Before Commit

```bash
PYTHONPATH=src python3 check_v2_quality.py
python3 check_structure.py
python3 check_docs.py
PYTHONPATH=src:. python3 -m pytest -q tests/v2
```
