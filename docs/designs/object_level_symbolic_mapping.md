# Technical Design Specification: Object-Level Symbolic Mapping & Grounding

- **Feature Name:** Object-Level Symbolic Mapping & Fine-Grained Attribute Retrieval
- **Status:** Approved Post-Goldfish Review (Ready for Implementation)
- **Target Components:** `backend/app/retrieval/search_engine.py`, `backend/app/retrieval/vlm_artifacts.py`, `backend/app/db/schemas.py`, `backend/app/pipeline/ingestion_manager.py`
- **Specification Path:** `docs/designs/object_level_symbolic_mapping.md`

---

## 1. Context & Synthesis of Problem

Current retrieval relies on:
1. **SigLIP 2 (NaFlex 768-dim):** Dense visual frame embedding.
2. **CapRL-Qwen3VL-4B:** Scene-level dense captioning and structured JSON artifact generation.
3. **Hybrid RRF Retrieval:** Reciprocal Rank Fusion between visual cosine similarity and BM25 text match on caption summaries.

### The Root Cause of Small-Attribute Misses (Identified by `egm-zoom-out`)
During video ingestion, `CapRL-Qwen3VL` **already extracts** structured `objects` and `attributes` for every scene and records them into `vlm_caption_artifacts_v1` (`structured_json`). However, `search_engine.py` previously queried only `caption_text`, completely ignoring the structured object tag arrays.

---

## 2. Architectural Decision: Two-Stage Hybrid Strategy

Following findings from `egm-zoom-out`, `egm-design`, and `egm-implementation-readiness`, the architecture adopts an efficient two-tier design:

### Tier 1 (Zero-Cost Baseline - Immediate Win): Index Existing Structured Objects
- Expose and index the already-extracted `objects` and `attributes` from `vlm_caption_artifacts_v1`.
- Add an `object_tokens` search stage to `search_engine.py` using existing LanceDB tables.
- **Cost:** 0 new models, 0 extra VRAM, 0 ingestion latency overhead.

### Tier 2 (Optional High-Precision Grounding): Open-Vocabulary Object Detector (YOLO-World)
- **Ingestion Execution:** Strictly asynchronous Phase 2 (background task) to protect the Phase 1 Fast Ingestion SLA (<45s).
- **VRAM Safety:** Dynamic memory check via `torch.cuda.mem_get_info()`. If free VRAM < 2.5 GB, route inference to ONNX Runtime CPU.
- **Worker Subprocess:** Executed in dedicated inference worker on port 8011 (`contracts.py`, `client.py`).

---

## 3. Storage Schema: LanceDB `frame_objects_v1` (PyArrow Native)

Per `egm-implementation-readiness` audit, strictly adhere to the project's PyArrow conventions:

```python
import pyarrow as pa

FRAME_OBJECT_SCHEMA = pa.schema([
    pa.field("id", pa.string()),
    pa.field("video_id", pa.string()),
    pa.field("scene_id", pa.string()),
    pa.field("frame_id", pa.string()),
    pa.field("timestamp", pa.float32()),
    pa.field("frame_path", pa.string()),
    pa.field("objects_json", pa.string()),  # Serialized list[dict] with bbox [ymin, xmin, ymax, xmax], label, conf
    pa.field("object_text", pa.string()),   # Space-separated tag string for Tantivy FTS
    pa.field("detector_model", pa.string()),
    pa.field("created_at", pa.string()),
])
```

- Integrated into `LanceDBManager._init_tables()`, `create_indices()`, and `delete_video()` cascading deletion.

---

## 4. Search & Triple-Rank Fusion (RRF Mathematical Calibration)

Per `egm-design` audit, **discard uncalibrated linear addition** ($\alpha \cdot \text{SigLIP} + \beta \cdot \text{BM25}$). Use scale-invariant **3-Way Reciprocal Rank Fusion (RRF)**:

```python
# In backend/app/retrieval/search_engine.py
route_info = self.query_router.route(query)
has_concrete_object = bool(route_info.get("prompts"))

object_rows = self._query_object_fts(query, video_id)
object_rank = [
    {"id": str(r["frame_id"]), "timestamp": float(r["timestamp"]), "score": float(r["_score"])}
    for r in object_rows
]

weights = (
    {"visual": 0.40, "caption": 0.25, "object": 0.35}
    if (has_concrete_object and object_rank)
    else {"visual": 0.55, "caption": 0.45, "object": 0.0}
)

fused = self.rrf.fuse(
    {"visual": visual_rank, "caption": caption_rank, "object": object_rank},
    weights=weights,
    k=60
)
```

- Maintains strict compatibility with existing Platt scaling calibration (`_probability()`) and UI temporal heatmaps.

---

## 5. Implementation Roadmap

1. **Phase A (Immediate, 30 lines):** Index and search existing `structured_json` in `search_engine.py`.
2. **Phase B (Detector Service):** Add YOLO-World worker contract to `inference_worker` and register PyArrow `frame_objects_v1` in `db_manager`.
3. **Phase C (Verification & Metrics):** Run `evaluation/compute_metrics.py` to measure mAP improvements on attribute queries.
