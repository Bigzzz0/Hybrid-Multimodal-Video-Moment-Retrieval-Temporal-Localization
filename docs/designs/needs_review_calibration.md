# Stage-3 → Stage-4 Disagreement Calibration (`needs_review >= 0.50`)

## Context & Empirical Evidence

On the 16-clip held-out CCTV/anomaly evaluation set (`14` anomaly + `2` normal controls), we compared Stage-3 pre-triage (`LiquidAI/d1-3B` + YOLO kinematics) against four Stage-4 VLM judges/captioners:

| Model / Stage | Role Tested | TP / FP / TN / FN | Recall | Precision | F1 | Key Finding |
|---|---|---:|---:|---:|---:|---|
| **Stage 3 (`d1-3B` + Kinematics `>= 0.38`)** | Pre-triage | **13 / 0 / 2 / 1** | **92.9%** | 100% | **0.9630** | Best anomaly detector on CCTV; missed only `Stealing036` (`0.2663`) |
| **`Qwen3-VL-8B Q4_K_M`** | Captioner + Judge | 9 / 0 / 2 / 5 | 64.3% | 100% | 0.7826 | Strong consequence semantics (shattered glass, collapsed display, weapon); conservative refutations on `Arson022`, `Explosion028`, `Shoplifting049` |
| **`CapRL-Video-4B Q6_K`** | Dense Captioner + Judge | 8 / 0 / 2 / 6 | 57.1% | 100% | 0.7273 | Rich object/color captions (`2.44s/call`, `+5.0 GB VRAM`, 100% valid JSON); missed `CAVIAR` falls and `Vandalism036` glass collapse |
| **`Cosmos-Reason2-2B Q8_0`** | CoT Reasoning Judge | 9→10 / 0 / 2 / 5→4 | 64.3–71.4% | 100% | 0.7826–0.8333 | `1–2 / 2` direct FPs on normal controls; sensitive to sparse-keyframe jumps; greedy decoding loops |
| **`Cosmos-Reason2-8B Q4_K_M`** | CoT Reasoning Judge | 9→12 / 0 / 2 / 5→2 | 64.3–85.7% | 100% | 0.7826–0.9231 | `+10.0 GB VRAM` (`11.3 GB` total), `~6s/call`, stochastic variance, and VideoPhy glitch bias (`"glitch or editing error"`) |

## Decision

1. Retain **`LiquidAI/d1-3B`** as the primary Stage-3 anomaly detector and **`Qwen3-VL-8B-Instruct Q4_K_M`** as the primary Stage-4 captioner/confirmer (`CAPTION_PRIMARY_BACKEND = "qwen3_vl_8b_q4km"`).
2. Unify the strong-signal threshold via `settings.D1_NEEDS_REVIEW_THRESHOLD = 0.50` across Pass-1 (`6` frames), Pass-2 dense raw-video re-check (`8` frames), and Stage-4 disagreement retention (`needs_review`, bounded in `[max(0.45, D1_RISK_THRESHOLD + 0.02), 0.68]`).
3. Keep `flagged -> refuted (<= 0.20)` active strictly for borderline `[0.38, 0.50)` signals to prevent normal-scene false positives, and ensure rejected VLM `action_tags` do not leak into `needs_review` rows (`save_resp.action_tags`).
4. Provide `backend/scripts/recalibrate_triage_verdicts.py` (`--dry-run` / `--apply`) to upgrade historical `refuted` rows in `d1_triage_v2` whose reconstructed pre-VLM risk/flag crosses `0.50` via single-commit LanceDB `update(...)` with pre-apply JSON backup.
