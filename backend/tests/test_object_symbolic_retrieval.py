import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.retrieval.rank_fusion import ReciprocalRankFusion
from app.retrieval.search_engine import _lexical_score, HybridMomentSearchEngine


def test_rrf_three_way_fusion_with_objects():
    """Verify that 3-way RRF boosts frames matching structured object tags."""
    rrf = ReciprocalRankFusion(k=60)
    
    # Frame 1 has strong visual similarity, but no object match
    # Frame 2 has moderate visual similarity, but EXACT object match (e.g. yellow hat)
    ranked_lists = {
        "visual": [{"id": "frame1", "timestamp": 5.0, "score": 0.85},
                   {"id": "frame2", "timestamp": 15.0, "score": 0.70}],
        "caption": [{"id": "frame1", "timestamp": 5.0, "score": 0.50}],
        "object": [{"id": "frame2", "timestamp": 15.0, "score": 1.0}],
    }
    
    weights = {"visual": 0.40, "caption": 0.25, "object": 0.35}
    fused = rrf.fuse(ranked_lists, weights)
    
    assert "frame1" in fused
    assert "frame2" in fused
    assert "object" in fused["frame2"]["modality_scores"]
    assert fused["frame2"]["modality_scores"]["object"] > 0.0


def test_lexical_score_matches_structured_objects():
    """Verify lexical scorer matches attributes and objects from structured JSON."""
    structured = {
        "summary": "A student sits at the desk.",
        "objects": ["student", "chair", "yellow hat"],
        "attributes": ["blue shirt", "black backpack"],
    }
    tags = " ".join(structured["objects"] + structured["attributes"])
    full_text = f"{structured['summary']} {tags}"
    
    assert _lexical_score(full_text, "yellow hat") == 1.0
    assert _lexical_score(full_text, "blue shirt") == 1.0
    assert _lexical_score(full_text, "red hat") == 0.5  # hat matches, red does not

