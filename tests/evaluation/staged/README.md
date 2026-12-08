# Staged evaluation reports

Naming convention:

- `vX_vs_vY_retrieval.json / .md` — retrieval regression against the previous stage;
- `vX_vs_vY_quality.json / .md` — final-answer quality regression against the
  previous stage;
- `vX_vs_vY_citation.json / .md` — claim-level citation precision/recall/F1
  against the previous stage;
- `vX_vs_vY_paired.json / .md` — paired judge of pre-repair vs post-repair
  answers within the same run;
- `v6.2_reverted_vs_v6.1_*.json / .md` — retained regression evidence for the
  reverted LLM-verifier stage;
- `v5_quality_summary.json / .md` — cumulative quality table for v4 → v5.3.

Each comparison JSON is self-contained: it stores the baseline/current
summaries and the per-case records (answer, context, rule metrics, judge
scores, critic metadata). The raw `data/staged/*.json` reports are local
artifacts and are intentionally not committed.

The v5 quality runs use `candidate_k=10`, `coarse_k=5`, structural graph
expansion disabled, and the same retrieval settings for baseline and current.
The v6 runs add `--citation-repair`; v6.3 additionally uses
`--citation-retry`, which is skipped for GraphRAG routes to avoid the
long-tail graph-retrieval hang.
