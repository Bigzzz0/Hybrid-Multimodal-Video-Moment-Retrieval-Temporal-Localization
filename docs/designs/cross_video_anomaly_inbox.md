# Cross-Video Anomaly Inbox, Persistent Triage Reviews & Incident Export

## Context & Problem

Moment Search (`/`) supported Cross-Video Search across all indexed cameras, while Hallway/CCTV Anomaly Screening (`/events`) previously inspected only one selected video at a time and stored operator triage decisions (`confirmed`, `dismissed`, `note`) in browser `localStorage`. Three UI polish gaps also remained for `needs_review` alerts (`0.45–0.68`): sidebar percentage badges rendered red instead of amber, Thai KPI copy displayed a redundant `+` sign, and `buildRiskHeatmap` allowed kinematic confidences to inflate `needs_review` peaks up to `0.85`.

## Architecture Decisions

1. **Single Source of Truth (`triage_reviews_v1`):**
   - Dedicated LanceDB table `triage_reviews_v1` (`id`, `video_id`, `scene_id`, `status`, `note`, `updated_at`), keyed by `f"{video_id}:{scene_id}"`.
   - `PUT /api/v1/videos/{video_id}/triage-alerts/{scene_id}/review` performs thread-locked `merge_insert("id")` upserts (with `delete + add` fallback) and strict `_VIDEO_ID_RE` / `_SCENE_ID_RE` validation.
   - `delete_video()` cascade-deletes matching `triage_reviews_v1` rows, and browser `localStorage` review helpers were removed.

2. **Cross-Video Anomaly Inbox (`GET /api/v1/videos/triage-alerts`):**
   - Shared synchronous loader `_load_triage_alerts_sync` run via `run_in_threadpool` powers both single-video and `scope="all"` cross-video queries.
   - Reuses `VLMArtifactStore.caption_rows_bulk()` to batch-load captions without N+1 queries, inner-joins against active `videos` rows to exclude orphans, and projects only `["video_id", "scene_id", "timestamp", "frame_path"]` from `video_frames_v2` **after** filtering/sorting for thumbnail URLs (never reading `siglip2_vector`).
   - Frontend `/events` adds `"วิดีโอนี้"` | `"ทุกวิดีโอ"` scope toggle, `pendingOnly` filter, optimistic server-backed reviews with rollback, `AbortController` cancellation, race-safe deferred seek in `VideoPlayer.tsx`, and split `"all"`/`"video"` fetch effects so cross-video alert selection switches cameras smoothly without flashing a loading skeleton.

3. **CSV Incident Export & `needs_review` UI Polish:**
   - `frontend/src/lib/incidentExport.ts` exports filtered alerts with UTF-8 BOM + `\r\n` and OWASP formula-injection escaping (`= + - @` and leading `\t`/`\r`).
   - `needs_review` cards display amber `%` badges in `AnomalyAlertsSidebar.tsx`, capped kinematic boost (`evBoost = baseRisk`) in `buildRiskHeatmap()`, and clean Thai KPI copy `(${summary.needsReviewVlm} รอตรวจสอบ)`.
