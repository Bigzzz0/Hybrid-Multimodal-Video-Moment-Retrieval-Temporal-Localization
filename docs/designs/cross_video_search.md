# Technical Design Spec: Cross-Video Search (Multi-Camera Moment Retrieval)

> [!IMPORTANT]
> **Goldfish-Reviewed Spec:** Stress-tested in parallel by `egm-zoom-out`, `egm-design`, and `egm-implementation-readiness`. All blockers (HTML5 `<video src>` seek reset race, multi-video `vlm_verifier.verify()` crash/cache-poisoning, `global_score` scale inflation, LanceDB double-vector pull & FastAPI event-loop freeze) and major contract gaps have been fixed below.

## 1. Goal & Scope
Enable operators to search across **all indexed videos / hallway cameras simultaneously** from the Moment Search page (`/`), alongside existing single-video search (`scope: "video" | "all"`), using `SigLIP2 Base 768` + Thai/EN query expansion + Scene Captions + `d1_triage_v2` kinematics.

When a user clicks any moment returned from Camera B while Camera A is currently playing:
- `VideoPlayer` automatically loads Camera B, defers the seek cleanly until `loadedmetadata` fires (never losing `currentTime` to `<video src>` reload), displays Camera B's heatmap & moments, and keeps the Cross-Video Results Panel open.

Out of scope for this iteration:
- Cross-camera person Re-ID track stitching.
- Cross-video Video-RAG QA (QA remains scoped to the active `selectedVideo`).
- Sub-folder `video_ids` filtering or persistent `search_logs` analytics (YAGNI).

---

## 2. Architecture & Scoring Design (Goldfish-Refined)

```mermaid
flowchart LR
    Q[POST /api/v1/search/moment scope='all'] --> TP[run_in_threadpool]
    TP --> ENC[Encode Query Variants Once -> qvec]
    ENC --> LOOP[Stream 1 Compatible v2 Video at a Time via Arrow Projection]
    LOOP --> SCORE[Compute Unnormalized Visual Relevance + Bounded Boosts]
    SCORE --> MERGE[Global Top-K Selection]
    MERGE --> OPT{profile == 'accurate'?}
    OPT -->|Yes| VLM[Group Top-K by video_id -> verify per video]
    OPT -->|No| OUT[Attach video_id + filename + heatmaps_by_video]
    VLM --> OUT
```

### Key Technical Solutions
1. **Single Query-Vector Encoding + Memory-Bounded Streaming Over Videos:**
   - Encode query variants ONCE via shared `_encode_query_vector(query, release_after)`.
   - Iterate compatible v2 videos **one at a time**, reading only required columns (`select(["id", "scene_id", "timestamp", "frame_path", "siglip2_vector", "transition_energy"])` with fallback for unit-test mocks), normalizing & scoring via vectorized `matrix @ qvec`, extracting intervals with `boundary_extractor`, and releasing `matrix` before the next video (no 2 GB batch RAM spike on 135-min CCTV videos).
   - Run `search.py`'s SigLIP2 search paths via `run_in_threadpool` so `/stream` video playback and WebSockets never block.
2. **Comparable Cross-Video Score Without Breaking Single-Video Retrieval:**
   - Keep existing single-video `search_moments()` behavior and `92.86% R@1@IoU=0.5` metrics **100% untouched**.
   - In `search_all_videos()`, compute `visual_relevance = np.clip((cosine + 1.0) / 2.0, 0.0, 1.0)` (same `[0, 1]` scale as single-video), extract proposals over pure `visual_relevance` (never per-video `max_rrf` or min-max `_normalize_display()`!), and rank candidates using a bounded cross-video score:
     - `comparable_score = clip(max_visual_relevance + 0.08 * max_triage + 0.08 * max_caption_obj, 0.0, 1.0)`
   - Because `visual_relevance` noise is ~0.50–0.55 and triage/caption boosts are bounded `+0.08`, an unrelated hallway video with walking pedestrians cannot outrank a true visual match.
   - Set `candidate["rank_score"] = comparable_score` and `candidate["fast_score"] = comparable_score` uniformly across both `calibrated=True/False` and `accurate` fusion, and run global `no_match` thresholding when `calibrated=True`.
3. **Heterogeneous-Video Safe `accurate` VLM Verification:**
   - `CapRLQ6VisualReranker.verify()` decodes one `_video_path` and keys `qwen_verifications_v2` by one `video_id`.
   - Therefore `search_all_videos()` selects the top `verify_limit = min(settings.ACCURATE_VERIFY_TOP_K, len(all_candidates))` global candidates, **groups them by `video_id`**, and calls `vlm_verifier.verify(...)` **once per `video_id` group** using that video's own frames/filepath, shared `budget_seconds`, and `release_after=(group_idx == len(groups) - 1)`.
4. **Compact Per-Video Heatmaps:**
   - Populate `heatmaps_by_video[vid]` **only** for `video_id`s present in the final returned `moments` (capped at `<= 600` bins, scaled by `video_raw_peak / max(global_raw_peak, 1e-6)`).

---

## 3. Proposed Changes

### Component 1: Backend API, Schemas & Search Engine (`backend/app/`)

#### [MODIFY] [schemas.py](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/backend/app/db/schemas.py)
- Extend `MomentItem` with optional provenance:
  - `video_id: Optional[str] = None`
  - `video_filename: Optional[str] = None`
- Update `SearchQueryRequest`:
  - `video_id: Optional[str] = None` (validated with `^[A-Za-z0-9_-]{1,128}$` when present)
  - `scope: Literal["video", "all"] = "video"`
- Extend `SearchResponse`:
  - `scope: Literal["video", "all"] = "video"`
  - `searched_videos_count: int = 1`
  - `heatmaps_by_video: Dict[str, List[float]] = Field(default_factory=dict)`

#### [MODIFY] [search.py](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/backend/app/api/v1/search.py)
- Validate `req.query.strip()` (HTTP 400 if empty).
- Reject `backend == "gemma2"` with `req.scope == "all"` or empty `req.video_id` (HTTP 400).
- Strictly require `req.video_id` when `req.scope == "video"` (HTTP 400).
- Execute `search_engine.search_all_videos(...)` (when `scope == "all"`) or `search_engine.search_moments(...)` (when `scope == "video"`) inside `starlette.concurrency.run_in_threadpool`.

#### [MODIFY] [search_engine.py](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/backend/app/retrieval/search_engine.py)
- Extract shared helper `_encode_query_vector(query: str, release_after: bool = False) -> Tuple[List[Tuple[str, float]], np.ndarray]` used by both `search_moments()` and `search_all_videos()`.
- Extract shared helper `_is_video_compatible_fast(target: Dict[str, Any]) -> bool` checking `visual_index_version == settings.VISUAL_INDEX_VERSION` cleanly without redundant full-vector DB pulls in the cross-video hot loop (with safe fallback when columns are absent).
- Extract `_load_video_frames_projected(video_id: str) -> List[Dict[str, Any]]` using Arrow column projection `.select(["id", "video_id", "scene_id", "timestamp", "frame_path", "siglip2_vector", "transition_energy"])` when supported, falling back to `_rows`.
- Implement `search_all_videos(query: str, top_k: int = 5, profile: str = "fast") -> SearchResponse`:
  - Iterates compatible v2 videos (`_is_video_compatible_fast`); skips incompatible v1 videos with warning `"partial_legacy_skipped"`. If 0 compatible videos exist, returns HTTP 200 with `moments=[]` and `warnings=["no_compatible_videos"]`.
  - Scores frames per video against pre-computed `qvec`, localizes captions/object tags & `_d1_triage_frame_scores`, extracts intervals over pure `visual_relevance`, sets `rank_score = comparable_score`, collects candidate pool & releases per-video numpy matrices immediately.
  - Sorts global candidates by `comparable_score` desc, optionally groups top `ACCURATE_VERIFY_TOP_K` by `video_id` for `vlm_verifier.verify`, applies `_probability()` + `_group_candidates()` + `MomentItem` assembly with `video_id` and `video_filename`, and builds `heatmaps_by_video` strictly for winning `video_id`s.
  - Sets `video_id="__all__"`, `scope="all"`, `caption_status="mixed"`, `total_duration=0.0`, and `timeline_heatmap` to the top-1 winning video's heatmap (if any).

---

### Component 2: Frontend Cross-Video Search UI (`frontend/src/`)

#### [MODIFY] [types.ts](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/lib/types.ts), [api.ts](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/lib/api.ts) & [ui.ts](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/lib/ui.ts)
- `types.ts`: Add `video_id?: string | null; video_filename?: string | null;` on `MomentItem`; add `scope?: "video" | "all"; searched_videos_count?: number; heatmaps_by_video?: Record<string, number[]>;` on `SearchResponse`.
- `api.ts`: Update `apiClient.searchMoments(query, videoId, topK = 5, profile = "fast", signal?: AbortSignal, scope: "video" | "all" = "video")` sending `video_id: videoId || null, scope`.
- `ui.ts`:
  - Update `momentIdentity(moment)` to include `${moment.video_id ?? ""}:` so identical timestamps from different cameras never collide.
  - Add `"partial_legacy_skipped"` (`info`) and `"no_compatible_videos"` (`warning`) to `WARNING_COPY`.

#### [MODIFY] [useVideoWorkspace.ts](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/lib/useVideoWorkspace.ts) & [VideoPlayer.tsx](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/components/player/VideoPlayer.tsx)
- `useVideoWorkspace.ts`: Add optional options parameter to `selectVideo(video, options?: { preserveSearch?: boolean })`, forwarded to `onVideoChanged(video, options)`.
- `VideoPlayer.tsx`: Add `pendingSeekRef` + `prevStreamUrlRef` + `onLoadedMetadata` handler on `<video>`:
  - When `streamUrl` changes alongside `seekTime`, queue `pendingSeekRef.current = seekTime`, reset `isLoopActive`, `groundingArtifact`, `lastTrackRef`, and apply `currentTime` + `play()` cleanly inside `onLoadedMetadata` once video metadata is ready.
  - Only apply `currentTime` synchronously when `streamUrl` is unchanged and `readyState >= 1`.

#### [MODIFY] [SearchSection.tsx](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/components/search/SearchSection.tsx), [ResultsPanel.tsx](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/components/results/ResultsPanel.tsx) & [page.tsx](file:///c:/Users/User/Downloads/Video%20Event%20Retrieval/frontend/src/app/page.tsx)
- `SearchSection.tsx`:
  - Add optional backward-compatible props `searchScope?: "video" | "all"`, `onSearchScopeChange?: (s: "video" | "all") => void`, `videoCount?: number`.
  - Add Scope pill reusing existing `t("search.scope")`, `t("search.scope.video")`, `t("search.scope.all")` keys + `${videoCount}`; enable search submit when `(searchScope === "all" && (videoCount ?? 0) > 0) || Boolean(videoId)`.
- `ResultsPanel.tsx`:
  - Add optional props `searchScope?: "video" | "all"`, `searchedVideosCount?: number`.
  - Render `🎬 ${m.video_filename}` provenance pill when `m.video_filename` is set and `(searchScope === "all" || m.video_id !== selectedVideo?.id)`.
  - Compare `(activeMoment?.video_id ?? null) === (m.video_id ?? null)` in `isActive`, include `m.video_id` in React card `key`, resolve `const vid = m.video_id || selectedVideo?.id` in `handleExportSingle` / `handleExportAll`, skip `findMatchingScene(m)` if `m.video_id && m.video_id !== selectedVideo?.id`, do not clamp cross-video `context_t_end` to the wrong video's duration, and clear `expandedContextIndices` on new search (`moments` identity) rather than `selectedVideo?.id`.
- `page.tsx`:
  - Hold `searchScope: "video" | "all"` state; pass `{ preserveSearch: true }` in `switchVideoForMoment(m)` inside `handleSelectMoment` & `handleExpandContext` + top-1 auto-select.
  - Only call `clearSearchState()` in `onVideoChanged` when `!opts?.preserveSearch`.
  - Drive `VideoPlayer` `heatmapData` & `moments` strictly from `searchResult?.scope === "all"` (not the `searchScope` toggle pill).

---

## 4. Verification Plan
1. **Backend Pytest (`backend/tests/test_cross_video_search.py` + full 12-file suite):**
   - `encode_texts` called exactly ONCE for multi-video queries.
   - Irrelevant video (`visual_relevance=0.51` + routine person triage) CANNOT outrank true visual match (`visual_relevance=0.78`).
   - Legacy v1 videos skipped gracefully with `"partial_legacy_skipped"` warning; 0 compatible videos returns 200 with `"no_compatible_videos"`.
   - `accurate` profile groups top candidates by `video_id` when calling `vlm_verifier.verify`.
   - Event-loop non-blocking (`run_in_threadpool` invoked in `search.py`) and strict `_VIDEO_ID_RE` validation.
   - Re-run `verify_production_engine.py` confirming `92.86% R@1@IoU=0.5` zero regression.
2. **Frontend Vitest + Next.js 14 Production Build:**
   - Update/add Vitest specs for `momentIdentity` with `video_id`, `ResultsPanel` multi-video badges + export target `m.video_id`, `SearchSection` `"all"` scope toggle, and `VideoPlayer` `onLoadedMetadata` deferred seek on `streamUrl` change.
   - Run `cd frontend && npm.cmd test` and `cd frontend && npm.cmd run build`.
3. **Live Browser Verification:**
   - Test searching `"คนปั่นจักรยาน"` and hallway queries with `ทุกวิดีโอ` enabled, clicking results across different videos, verifying auto-switch + seek + heatmap update cleanly.
