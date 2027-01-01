# Agent documentation

- **System design** (Snowflake, dbt, Prefect, SageMaker, Lambda, security): [architecture.md](architecture.md) — read this before non-trivial changes that cross those boundaries.
- **Day-to-day dev** (Snowflake env, tests, commands): [development.md](development.md).
- **SageMaker training image** (build, push, container contract): [training-image.md](training-image.md).
- **Commands, layout, and enforced rules** for automation: [AGENTS.md](../AGENTS.md).
- **Terms**: [GLOSSARY.md](../GLOSSARY.md). **Decisions**: [adr/](adr/).
- [Offline forecast commands and inputs](screened-forecast.md) · [Retired experiments](adr/0019-retiring-experiments.md)
- **Human quick-start**: [README.md](../README.md).

Detailed evaluation notes, per-year tables, and real infra values live locally in `docs/internal/` (gitignored, not pushed).
