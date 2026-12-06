# Model evaluation results (Sample 7, Dec 6, 2026)

Written by `egoannot bench evaluate` (Gemini agent `harbor_agents/gemini_vlm.py`, run through Harbor 0.25).
What they mean, and their limits, are in [TECHNICAL.md](../../TECHNICAL.md#model-evaluation).

| Path | What it holds |
|---|---|
| `summary.md`, `summary.json` | Accuracy per model and task type with 95% intervals, the depth "lower hand" check, one lens vs both |
| `runs/<model>@<folder>.json` | Every scored trial: task, measured answer, model answer, reward, the model's reply, token counts |
| `jobs/` | Harbor's own job folders: per trial `result.json`, `agent/gemini.json` (request summary and reply), verifier output |

Each run stopped when the model's free-tier daily quota ran out, so a run covers only part of the 48 tasks
(`s7` = left lens, `s7_lr` = both lenses). Trials that hit the quota are recorded as crashed and never counted as
right. The tasks themselves (with frames) are in the release asset `robophi_sample_outputs.zip`, not in the
repository. Local absolute paths in Harbor's logs were rewritten to repo-relative (or `~`).
