---
name: twquant-factor-ablation
description: Register and run a paired factor, source-window, model-family, gate, calibration or overlap ablation for the 20:00 four-horizon forecast. Use with a sealed baseline and a private run directory.
---

# Compare one change on the full date-stock grid

- Before running, state the hypothesis, the single variable, and the reference. Use the command and archive handling in `docs/AUCTION_DIRECTION_SCOPE.md`.
- Pass the comparison recipes to `python -m twquant.horizon_next --root <private-run> ablate`. Examples include `--recipe raw_price --recipe price`, `--recipe logistic --recipe without_flow`, and `--recipe equal --recipe static --recipe dynamic`.
- Use the private SQLite trial ID and report. Failed or ineligible trials remain in the registry. Choose model settings using only the fixed-ten selection records. External evaluation rows and the already examined 126-date holdout provide evaluation only.
- Report rescued and newly wrong slots, total and timely coverage, both recalls, the five weakest stocks, probability scores and paired date-block intervals. Use the same evidence kind and label contract in both arms. A fit with no eligible distribution experts supplies only the direction fallback's evidence.
- Use the experiment guard before recommending a candidate for a separately frozen prospective window.
