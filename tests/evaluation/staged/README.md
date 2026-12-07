# Staged evaluation reports

Naming convention:

- `vX_vs_vY_retrieval.json / .md` — retrieval regression against the previous stage;
- `vX_vs_vY_quality.json / .md` — final-answer quality regression against the
  previous stage;
- `v5_quality_summary.json / .md` — cumulative quality table for v4 → v5.3.

Each comparison JSON is self-contained: it stores the baseline/current
summaries and the per-case records (answer, context, rule metrics, judge
scores, critic metadata). The raw `data/staged/*.json` reports are local
artifacts and are intentionally not committed.

The v5 quality runs use `candidate_k=10`, `coarse_k=5`, structural graph
expansion disabled, and the same retrieval settings for baseline and current.
