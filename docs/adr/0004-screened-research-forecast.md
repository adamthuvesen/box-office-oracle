# Use the screened four-week forecast for local research

Status: accepted for offline use

The research model uses dated evidence and out-of-year predictions that the v9 service cannot construct from its request. Keep the two contracts separate. `make forecast` runs the [screened model](../screened-forecast.md) locally. Its only fallback for insufficient evidence is the upstream estimate for that film. Missing private inputs stop the command.

Production still requires an independently validated forward pipeline, a matching serving contract, and an approved model package. A successful replay establishes implementation parity only.
