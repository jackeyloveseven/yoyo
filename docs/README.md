# Training Code v2 documentation

**AI Agent / 强模型快速接手顺序**：[`../CLAUDE.md`](../CLAUDE.md) → [`../ARCHITECTURE_V2.md`](../ARCHITECTURE_V2.md) → [`BUILDING.md`](BUILDING.md) → [`adr/`](adr/README.md)。

- [`algorithms/`](algorithms/) documents reusable mathematical contracts.
- [`models/`](models/) documents model-specific constraints that are not runtime state.
- [`characterizations/`](characterizations/) preserves bounded, reproducible engineering evidence.
- [`adr/`](adr/) records approved architecture decisions.
- [`sourcing/`](sourcing/) tracks the upstream watch list and the method-intake process.
- [`releases/`](releases/) archives past release notes for reference.
- [`REFACTORING_HANDOFF.md`](REFACTORING_HANDOFF.md) records the v1-to-v2 component extraction.
- [`BUILDING.md`](BUILDING.md) is the running build-and-decision log for whoever picks this up next.

Mutable job status, host inventory, handoff notes, incident timelines, and completed
TODO lists are stored by WebTrainer or immutable runtime receipts instead of this tree.
