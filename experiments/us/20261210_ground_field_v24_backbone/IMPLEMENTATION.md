# v2.4 execution ledger

Plan: Antigravity `GROUND_FIELD_V24_CONVERGENCE_AND_GATED_HYBRID_FOR_CODEX.md`, revision v2.4-rev2; user approved implementation and experiments on 2026-12-10.

- Architecture: opt-in shared-encoder hybrid, unchanged legacy state dictionaries; deterministic per-sample gate context and explicit no-real-observation fallback.
- Training: fresh matched shared initialization; stored common microbatch/hole sequences; separate best checkpoint and late-start patience; isolated v4 directory.
- Evaluation: paired development selection, common masks, time and spatial group intervals, frozen-mean/fixed-marginal calibration, comparative stratified diagnostics.
- Final review fixed: missing `dev_groups` replaced by station-ID-aligned 100 km `unit` lookup from split.csv; regression RED to GREEN.
- Final review fixed: diagnostic station macro RMSE now averages per-layout/per-station RMSE exactly as the selection statistic; multi-layout regression RED to GREEN.
- Pipeline fix: diagnostic panel no longer overwrites the population mask; integrated diagnostic regression RED to GREEN.
- Ruling: freeze auxiliary-density noninferiority margin at 0.15 mm with 0.10 mm point protection under the approved execution scope. This is an engineering tolerance; a different margin can change promotion near the boundary.
- Ruling: long-horizon descriptive persistence uses each model's predicted h0, preserving the same observable information. It is not oracle persistence using development target observations.
- No optional structural-attribution training activated. A positive Stage 1 result identifies the whole hybrid change, including additional parameters.
- Writing assistance: DeepSeek Flash, completed job `job-69718fb8-7636-4ed0-952b-c2411adae6b2`; README checked against the execution contract by Codex.

Validation receipts are recorded separately after real execution. No smoke/preflight checkpoint enters the scientific queue.
