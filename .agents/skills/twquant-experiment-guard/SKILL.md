---
name: twquant-experiment-guard
description: Audit 0050 Predict's private 20:00 horizon experiments for fixed-ten isolation, timestamp leakage, complete forecast slots, and safe publication. Use before freezing a candidate or reporting evidence.
---

# Audit a 20:00 horizon experiment

- Read the root AGENTS.md. Use the same date, validated roster, and 50-by-4 grid for every comparison. Keep missing slots and report unknown outcomes separately.
- Run `python -m twquant.horizon_next --root <private-run> audit --research <research-output>`. When a freeze already exists, include its `--pin`. Check the source fingerprints and the detected evidence class before citing a result.
- Run `python -m pytest tests/test_horizon_next.py tests/test_opening_horizons.py tests/test_horizon_paper.py`, `node --test tests/web_state.test.mjs` and `python -m twquant secrets audit`. The Python tests include a deliberately leaky prefix control and an external-stock perturbation.
- In the report, check fixed-ten-only fitting, the 19:50 and 19:55 snapshots, all due slots, both recalls, the weakest stocks, and the date-block interval. Cite historical, observed replay, synthetic, and actual timely shadow delivery by their recorded evidence classes.
- Use only the private shadow workspace for inferred probabilities and source receipts. Any change to a frozen input or model requires its own protocol.
