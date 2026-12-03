"""Hybrid pure-visual retrieval engine (frame embeddings + scene captions)."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.db.connection import db_manager
from app.db.schemas import MomentItem, SearchResponse
from app.pipeline.visual_encoder import SigLIP2VisualEncoder
from app.retrieval.boundary_extractor import TemporalBoundaryExtractor
from app.retrieval.query_expander import query_expander
from app.retrieval.rank_fusion import ReciprocalRankFusion
from app.retrieval.temporal_smoother import TemporalSmoother
from app.retrieval.vlm_verifier import vlm_verifier
from app.retrieval.query_router import query_router
from app.retrieval.grounding import grounding_orchestrator
from app.retrieval.vlm_artifacts import vlm_artifact_store
from app.inference.vlm_registry import get_variant


def _lexical_score(text: str, query: str) -> float:
    tokens = {token.casefold() for token in query.split() if token.strip()}
    if not text or not tokens:
        return 0.0
    haystack = text.casefold()
    return sum(1 for token in tokens if token in haystack) / len(tokens)


class HybridMomentSearchEngine:
    """Search every frame of one video and produce calibrated proposals."""

    def __init__(self) -> None:
        self.text_encoder = SigLIP2VisualEncoder()
        self.rrf = ReciprocalRankFusion(k=settings.DEFAULT_RRF_K)
        self.smoother = TemporalSmoother(default_sigma=settings.TEMPORAL_GAUSSIAN_SIGMA)
        self.boundary_extractor = TemporalBoundaryExtractor()
        self._calibration_cache: Optional[Dict[str, Any]] = None
        self._fusion_cache: Optional[Dict[str, float]] = None

    @staticmethod
    def _fuse_accurate_score(base: float, sam_score: float = 0.0, vlm_confidence: Optional[float] = None, vlm_present: bool = True, **legacy: Any) -> float:
        # Keep the old keyword contract for persisted/test callers while the
        # production implementation is model-neutral and runs CapRL Q6.
        if vlm_confidence is None and "qwen_confidence" in legacy:
            vlm_confidence = legacy["qwen_confidence"]
        if "qwen_present" in legacy:
            vlm_present = bool(legacy["qwen_present"])
        if vlm_confidence is not None and not vlm_present:
            return base * 0.20
        if sam_score > 0.0 and vlm_confidence is not None:
            return 0.45 * base + 0.25 * sam_score + 0.30 * vlm_confidence
        if vlm_confidence is not None:
            return 0.60 * base + 0.40 * vlm_confidence
        if sam_score > 0.0:
            return 0.55 * base + 0.45 * sam_score
        return base

    @staticmethod
    def _rows(table: Any, where: Optional[str] = None, limit: int = 5000) -> List[Dict[str, Any]]:
        try:
            search = table.search()
            if where:
                search = search.where(where)
            return search.limit(limit).to_list()
        except Exception:
            try:
                rows = table.to_arrow().to_pylist()
            except Exception:
                return []
            if where and " = '" in where:
                key, value = where.split(" = '", 1)
                rows = [row for row in rows if str(row.get(key)) == value.rstrip("'")]
            return rows[:limit]

    def _caption_rows(self, query: str, video_id: str) -> List[Dict[str, Any]]:
        """Search active versioned captions and structured object tags, then retain legacy captions as fallback."""
        try:
            artifact_rows = vlm_artifact_store.caption_rows(video_id, settings.CAPTION_PRIMARY_BACKEND)
            if not artifact_rows and settings.CAPTION_FALLBACK_BACKEND:
                artifact_rows = vlm_artifact_store.caption_rows(video_id, settings.CAPTION_FALLBACK_BACKEND)
        except Exception:
            artifact_rows = []
        if artifact_rows:
            for row in artifact_rows:
                caption_text = str(row.get("caption", ""))
                structured_raw = str(row.get("structured_json", "") or "")
                object_text = ""
                if structured_raw:
                    try:
                        structured = json.loads(structured_raw)
                        objs = structured.get("objects", []) or []
                        attrs = structured.get("attributes", []) or []
                        acts = structured.get("actions", []) or []
                        temp_ev = structured.get("temporal_events", []) or []
                        act_tags = structured.get("action_tags", []) or []
                        tags = (
                            [str(x) for x in objs if x]
                            + [str(x) for x in attrs if x]
                            + [str(x) for x in acts if x]
                            + [str(x) for x in temp_ev if x]
                            + [str(x).replace("_", " ") for x in act_tags if x]
                        )
                        if tags:
                            object_text = " ".join(tags)
                    except Exception:
                        pass
                caption_score = _lexical_score(caption_text, query)
                object_score = _lexical_score(object_text, query) if object_text else 0.0
                row["_caption_score"] = float(caption_score)
                row["_object_score"] = float(object_score)
                row["_score"] = float(max(caption_score, object_score))
            return [row for row in artifact_rows if float(row.get("_score", 0.0)) > 0.0]

        # Existing videos may only have the legacy Qwen caption column while
        # their new Q6 artifact backfill is still pending.
        table = db_manager.get_table("scenes_v2")
        rows: List[Dict[str, Any]] = []
        try:
            rows = table.search(query, query_type="fts").where(
                f"video_id = '{video_id}' AND caption_status = 'generated'"
            ).limit(200).to_list()
        except Exception:
            all_rows = self._rows(table, f"video_id = '{video_id}'", 5000)
            rows = [row for row in all_rows
                    if row.get("caption_status") == "generated" and _lexical_score(str(row.get("caption", "")), query) > 0]
            for row in rows:
                row["_score"] = _lexical_score(str(row.get("caption", "")), query)
        return rows

    def _load_calibration(self) -> Optional[Dict[str, Any]]:
        if self._calibration_cache is not None:
            return self._calibration_cache
        path = Path(settings.CALIBRATION_ARTIFACT_PATH)
        if not path.exists():
            self._calibration_cache = None
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("index_version") != settings.VISUAL_INDEX_VERSION:
                return None
            if data.get("model_id") != settings.SIGLIP2_MODEL_ID:
                return None
            self._calibration_cache = data
            return data
        except Exception:
            return None

    def _fusion_weights(self) -> Tuple[float, float]:
        if self._fusion_cache is None:
            try:
                data = json.loads(Path(settings.FUSION_ARTIFACT_PATH).read_text(encoding="utf-8"))
                if data.get("index_version") not in {None, settings.VISUAL_INDEX_VERSION}:
                    raise ValueError("fusion artifact index version mismatch")
                if data.get("model_id") not in {None, "", settings.SIGLIP2_MODEL_ID}:
                    raise ValueError("fusion artifact model mismatch")
                visual = float(data.get("visual_weight", settings.DEFAULT_WEIGHT_VISUAL))
                caption = float(data.get("caption_weight", settings.DEFAULT_WEIGHT_CAPTION))
                total = max(1e-8, visual + caption)
                self._fusion_cache = {"visual": visual / total, "caption": caption / total}
            except Exception:
                self._fusion_cache = {"visual": settings.DEFAULT_WEIGHT_VISUAL, "caption": settings.DEFAULT_WEIGHT_CAPTION}
        return self._fusion_cache["visual"], self._fusion_cache["caption"]
    def _probability(self, raw_score: float, display_score: float) -> Tuple[float, bool, Optional[float]]:
        artifact = self._load_calibration()
        if not artifact:
            # This is explicitly uncalibrated; display score keeps the API
            # useful for development without pretending it is a probability.
            return float(np.clip(display_score, 0.0, 1.0)), False, None
        slope = float(artifact.get("slope", 1.0))
        intercept = float(artifact.get("intercept", -0.5))
        value = slope * float(raw_score) + intercept
        probability = float(1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0))))
        return probability, True, float(artifact.get("no_match_threshold", settings.NO_MATCH_THRESHOLD))

    @staticmethod
    def _interval_overlap_ratio(left: Dict[str, Any], right: Dict[str, Any]) -> float:
        """Return intersection divided by the shorter interval length."""
        left_start, left_end = float(left.get("t_start", 0.0)), float(left.get("t_end", 0.0))
        right_start, right_end = float(right.get("t_start", 0.0)), float(right.get("t_end", 0.0))
        intersection = max(0.0, min(left_end, right_end) - max(left_start, right_start))
        shorter = max(1e-6, min(left_end - left_start, right_end - right_start))
        return intersection / shorter

    @classmethod
    def _same_event(cls, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        overlap = cls._interval_overlap_ratio(left, right)
        left_start, left_end = float(left.get("t_start", 0.0)), float(left.get("t_end", 0.0))
        right_start, right_end = float(right.get("t_start", 0.0)), float(right.get("t_end", 0.0))
        contains = (left_start <= right_start and left_end >= right_end) or (right_start <= left_start and right_end >= left_end)
        left_center = (left_start + left_end) / 2.0
        right_center = (right_start + right_end) / 2.0
        return overlap >= 0.70 or (contains and abs(left_center - right_center) <= 2.0)

    @classmethod
    def _group_candidates(cls, scored: List[Tuple[float, Dict[str, Any]]]) -> List[Tuple[float, Dict[str, Any]]]:
        """Collapse multi-scale proposals that describe one event.

        Candidates are first grouped by interval containment/overlap. The
        winning interval remains the primary moment while the union is exposed
        as optional context bounds for the UI. Disjoint events are untouched.
        """
        groups: List[List[Tuple[float, Dict[str, Any]]]] = []
        for item in scored:
            matches = [group for group in groups if any(cls._same_event(item[1], member[1]) for member in group)]
            if not matches:
                groups.append([item])
                continue
            target = matches[0]
            target.append(item)
            for other in matches[1:]:
                target.extend(other)
                groups.remove(other)

        grouped: List[Tuple[float, Dict[str, Any]]] = []
        for group in groups:
            # Highest probability wins; when effectively tied prefer the
            # narrower interval because it is more useful for precise seeking.
            best_probability = max(probability for probability, _ in group)
            near_best = [item for item in group if best_probability - item[0] <= 0.03]
            probability, primary = min(
                near_best,
                key=lambda item: (float(item[1].get("t_end", 0.0)) - float(item[1].get("t_start", 0.0)), -item[0], float(item[1].get("t_start", 0.0))),
            )
            context_start = min(float(candidate.get("t_start", 0.0)) for _, candidate in group)
            context_end = max(float(candidate.get("t_end", 0.0)) for _, candidate in group)
            primary = dict(primary)
            primary["context_t_start"] = context_start
            primary["context_t_end"] = context_end
            grouped.append((probability, primary))
        return grouped

    @staticmethod
    def _load_triage_rows(video_id: str) -> List[Dict[str, Any]]:
        """Load valid d1_triage_v2 rows for video_id, cleanly falling back to d1_triage_v1."""
        vid = str(video_id)
        for table_name in ("d1_triage_v2", "d1_triage_v1"):
            try:
                tbl = db_manager.get_table(table_name)
                rows = HybridMomentSearchEngine._rows(tbl, f"video_id = '{vid}'", 10000)
                valid = [
                    r for r in rows
                    if str(r.get("scene_id") or "") and str(r.get("video_id") or "") == vid
                ]
                if valid:
                    return valid
            except Exception:
                continue
        return []

    @staticmethod
    def _extract_triage_intents(query: str) -> Dict[str, Any]:
        """Span-masked longest-match Thai/English intent extractor preventing substring collisions."""
        q_low = " ".join((query or "").casefold().split())
        if not q_low:
            return {"wants_risk": False, "wants_walk": False, "wants_vehicle": False, "wanted_tags": set(), "wanted_colors": set()}

        # Longest phrases are matched and masked first so "รถยนต์วิ่งผ่าน" never triggers "วิ่ง",
        # and "คนเดินวน" never triggers normal "เดิน".
        phrase_intents: List[Tuple[str, Tuple[str, ...]]] = [
            # Vehicle motion disambiguators (MUST mask before "วิ่ง")
            ("รถยนต์วิ่งผ่าน", ("vehicle",)),
            ("รถยนต์แล่นผ่าน", ("vehicle",)),
            ("รถยนต์ขับผ่าน", ("vehicle",)),
            ("รถยนต์วิ่ง", ("vehicle",)),
            ("รถวิ่งผ่าน", ("vehicle",)),
            ("รถวิ่ง", ("vehicle",)),
            ("วิ่งผ่าน", ("vehicle",)),
            ("รถกระบะ", ("vehicle",)),
            ("รถบรรทุก", ("vehicle",)),
            ("มอเตอร์ไซค์", ("vehicle",)),
            ("จักรยาน", ("vehicle",)),
            ("รถยนต์", ("vehicle",)),
            ("รถตู้", ("vehicle",)),
            ("รถบัส", ("vehicle",)),
            ("รถเมล์", ("vehicle",)),
            ("bicycle", ("vehicle",)),
            ("vehicle", ("vehicle",)),
            ("driving", ("vehicle",)),
            ("truck", ("vehicle",)),
            ("bike", ("vehicle",)),
            ("car", ("vehicle",)),
            ("รถ", ("vehicle",)),
            # Hallway action & anomaly phrases (MUST mask before "เดิน", "ยืน", "นั่ง")
            ("วางกระเป๋าทิ้งไว้", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("ทิ้งกระเป๋า", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("ลืมกระเป๋า", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("unattended bag", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("abandoned bag", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("left bag", ("unattended_bag_drop", "object_drop_or_theft", "risk")),
            ("คนเดินวน", ("loitering_pacing", "risk")),
            ("เดินวนเวียน", ("loitering_pacing", "risk")),
            ("เดินไปมา", ("loitering_pacing", "risk")),
            ("เดินวน", ("loitering_pacing", "risk")),
            ("pacing back and forth", ("loitering_pacing", "risk")),
            ("loitering", ("loitering_pacing", "risk")),
            ("loiter", ("loitering_pacing", "risk")),
            ("pacing", ("loitering_pacing", "risk")),
            ("prowl", ("loitering_pacing", "risk")),
            ("ก้มเก็บของ", ("bending_picking_up",)),
            ("ก้มหยิบของ", ("bending_picking_up",)),
            ("ก้มลงพื้น", ("bending_picking_up",)),
            ("นั่งยอง", ("bending_picking_up",)),
            ("picking up", ("bending_picking_up",)),
            ("pick up", ("bending_picking_up",)),
            ("bending down", ("bending_picking_up",)),
            ("crouching", ("bending_picking_up",)),
            ("crouch", ("bending_picking_up",)),
            ("stooping", ("bending_picking_up",)),
            ("ก้มเก็บ", ("bending_picking_up",)),
            ("ก้ม", ("bending_picking_up",)),
            ("คนวิ่งหนี", ("running_rushing", "risk")),
            ("วิ่งหนี", ("running_rushing", "risk")),
            ("วิ่งไล่", ("running_rushing", "risk")),
            ("คนวิ่ง", ("running_rushing",)),
            ("running", ("running_rushing",)),
            ("sprinting", ("running_rushing",)),
            ("rushing", ("running_rushing",)),
            ("sprint", ("running_rushing",)),
            ("jogging", ("running_rushing",)),
            ("วิ่ง", ("running_rushing",)),
            ("นอนบนพื้น", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("เป็นลม", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("หกล้ม", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("collapsed", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("collapse", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("falling", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("faint", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("ล้ม", ("falling_collapsed", "falling_or_fighting", "risk")),
            ("จับลูกบิด", ("peering_or_tampering", "risk")),
            ("งัดตู้", ("peering_or_tampering", "risk")),
            ("ล็อกเกอร์", ("peering_or_tampering", "risk")),
            ("ชะโงกมอง", ("peering_or_tampering", "risk")),
            ("แอบส่อง", ("peering_or_tampering", "risk")),
            ("แอบดู", ("peering_or_tampering", "risk")),
            ("tampering", ("peering_or_tampering", "risk")),
            ("tamper", ("peering_or_tampering", "risk")),
            ("peering", ("peering_or_tampering", "risk")),
            ("peeking", ("peering_or_tampering", "risk")),
            ("doorknob", ("peering_or_tampering", "risk")),
            ("locker", ("peering_or_tampering", "risk")),
            ("รื้อกระเป๋า", ("object_drop_or_theft", "risk")),
            ("หอบอุปกรณ์", ("object_drop_or_theft", "risk")),
            ("ขโมย", ("object_drop_or_theft", "risk")),
            ("steal", ("object_drop_or_theft", "risk")),
            ("theft", ("object_drop_or_theft", "risk")),
            ("shoplift", ("object_drop_or_theft", "risk")),
            ("rummag", ("object_drop_or_theft", "risk")),
            ("ขโมยของ", ("object_drop_or_theft", "risk")),
            ("แอบหยิบ", ("object_drop_or_theft", "risk")),
            ("หลบหลังเสา", ("evasive_behavior", "risk")),
            ("หลบมุม", ("evasive_behavior", "risk")),
            ("evasive", ("evasive_behavior", "risk")),
            ("hiding", ("evasive_behavior", "risk")),
            ("ผลักกัน", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("ขว้างของ", ("fighting_or_vandalism", "physical_altercation", "falling_or_fighting", "risk")),
            ("เตะประตู", ("fighting_or_vandalism", "physical_altercation", "falling_or_fighting", "risk")),
            ("ชกต่อย", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("ทำร้าย", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("ทะเลาะ", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("ปล้น", ("fighting_or_vandalism", "weapon_or_threatening", "object_drop_or_theft", "risk")),
            ("อาวุธ", ("fighting_or_vandalism", "weapon_or_threatening", "risk")),
            ("ขู่", ("fighting_or_vandalism", "weapon_or_threatening", "risk")),
            ("vandal", ("fighting_or_vandalism", "physical_altercation", "falling_or_fighting", "risk")),
            ("fight", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("assault", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("punch", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("robbery", ("fighting_or_vandalism", "weapon_or_threatening", "object_drop_or_theft", "risk")),
            ("weapon", ("fighting_or_vandalism", "weapon_or_threatening", "risk")),
            ("shov", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("kick", ("fighting_or_vandalism", "physical_altercation", "altercation_proximity_burst", "falling_or_fighting", "risk")),
            ("ไฟไหม้", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("วางเพลิง", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("ระเบิด", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("ควัน", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("explosion", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("flames", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("arson", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("smoke", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            ("fire", ("fire_or_explosion", "fire_smoke_or_explosion", "risk")),
            # General risk / anomaly terms
            ("น่าสงสัย", ("risk",)),
            ("ผิดปกติ", ("risk",)),
            ("บุกรุก", ("risk",)),
            ("อันตราย", ("risk",)),
            ("suspicious", ("risk",)),
            ("intrusion", ("risk",)),
            ("anomal", ("risk",)),
            ("danger", ("risk",)),
            # Routine walking (after loitering/pacing masked out)
            ("คนเดินผ่าน", ("walk",)),
            ("เดินผ่าน", ("walk",)),
            ("กำลังเดิน", ("walk",)),
            ("คนเดิน", ("walk",)),
            ("pedestrian", ("walk",)),
            ("walking", ("walk",)),
            ("stroll", ("walk",)),
            ("walk", ("walk",)),
            ("เดิน", ("walk",)),
        ]
        phrase_intents.sort(key=lambda item: len(item[0]), reverse=True)

        masked = q_low
        wants_risk = False
        wants_walk = False
        wants_vehicle = False
        wanted_tags: set[str] = set()

        for phrase, intents in phrase_intents:
            if phrase in masked:
                masked = masked.replace(phrase, " " * len(phrase))
                for intent in intents:
                    if intent == "risk":
                        wants_risk = True
                    elif intent == "walk":
                        wants_walk = True
                    elif intent == "vehicle":
                        wants_vehicle = True
                    else:
                        wanted_tags.add(intent)

        color_groups = {
            "dark": ("สีดำ", "ดำ", "เข้ม", "black", "dark"),
            "white_light": ("สีขาว", "ขาว", "สีเงิน", "บรอนซ์", "เทา", "white", "silver", "light", "gray", "grey"),
            "red_orange": ("สีแดง", "แดง", "สีส้ม", "ส้ม", "red", "orange"),
            "blue": ("สีน้ำเงิน", "น้ำเงิน", "สีฟ้า", "ฟ้า", "blue", "navy", "cyan"),
            "green_yellow": ("สีเขียว", "เขียว", "สีเหลือง", "เหลือง", "green", "yellow"),
        }
        wanted_colors = {cname for cname, terms in color_groups.items() if any(t in q_low for t in terms)}

        return {
            "wants_risk": wants_risk,
            "wants_walk": wants_walk,
            "wants_vehicle": wants_vehicle,
            "wanted_tags": wanted_tags,
            "wanted_colors": wanted_colors,
        }

    @classmethod
    def _compute_d1_triage_signals(cls, video_id: str, query: str) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], Dict[str, Any]]:
        intents = cls._extract_triage_intents(query)
        wants_risk = intents["wants_risk"]
        wants_walk = intents["wants_walk"]
        wants_vehicle = intents["wants_vehicle"]
        wanted_tags = intents["wanted_tags"]
        wanted_colors = intents["wanted_colors"]

        if not (wants_risk or wants_walk or wants_vehicle or wanted_tags or wanted_colors):
            return {}, {}, intents

        rows = cls._load_triage_rows(video_id)
        if not rows:
            return {}, {}, intents

        scores: Dict[str, float] = {}
        row_by_scene: Dict[str, Dict[str, Any]] = {}
        threshold = float(getattr(settings, "D1_RISK_THRESHOLD", 0.38))

        for row in rows:
            sid = str(row.get("scene_id") or "")
            if not sid:
                continue
            row_by_scene[sid] = row
            raw_d1 = float(row.get("d1_risk_score", 0.0) or 0.0)
            fused_val = row.get("fused_risk_score")
            risk = float(fused_val) if fused_val is not None else raw_d1
            if risk == 0.0 and raw_d1 > 0.0:
                risk = raw_d1
            person_p = float(row.get("person_prob", 0.0) or 0.0)
            vehicle_p = float(row.get("vehicle_prob", 0.0) or 0.0)
            behavior = str(row.get("behavior_label") or "")
            color = str(row.get("primary_color") or "none")
            vlm_status = str(row.get("vlm_status") or "unverified")

            try:
                action_tags = set(json.loads(str(row.get("action_tags_json") or "[]")))
            except Exception:
                action_tags = set()
            try:
                flags = json.loads(str(row.get("flags_json") or "{}"))
                if not isinstance(flags, dict):
                    flags = {}
            except Exception:
                flags = {}
            try:
                kin = json.loads(str(row.get("kinematics_json") or "{}"))
                kin_events = list(kin.get("events") or []) if isinstance(kin, dict) else []
            except Exception:
                kin_events = []

            kin_tags = {str(ev.get("tag") or "") for ev in kin_events if ev.get("tag")}
            all_scene_tags = set(action_tags) | kin_tags
            if behavior:
                all_scene_tags.add(behavior)

            signals: List[float] = []
            if wanted_tags:
                matched = wanted_tags.intersection(all_scene_tags)
                if matched:
                    tag_score = 0.85
                    for tag in matched:
                        if tag in flags:
                            tag_score = max(tag_score, float(flags.get(tag, 0.0) or 0.0))
                        for ev in kin_events:
                            if str(ev.get("tag") or "") == tag:
                                tag_score = max(tag_score, float(ev.get("confidence", 0.0) or 0.0))
                    signals.append(min(1.0, max(0.65, tag_score)))
                else:
                    # Check soft orthogonal flag probability even if below hard tag threshold
                    for tag in wanted_tags:
                        flag_p = float(flags.get(tag, 0.0) or 0.0)
                        if flag_p >= 0.40:
                            signals.append(min(0.85, flag_p))

            if wants_risk and risk > 0.0:
                signals.append(min(1.0, risk * 1.25 if risk >= threshold else risk * 0.6))
            if wants_walk and (behavior in {"walking_transit", "routine_activity"} or person_p >= 0.5):
                signals.append(max(0.5 if behavior in {"walking_transit", "routine_activity"} else 0.0, person_p))
            if wants_vehicle and (behavior == "vehicle_driving" or vehicle_p >= 0.5):
                signals.append(max(0.5 if behavior == "vehicle_driving" else 0.0, vehicle_p))
            if wanted_colors and color in wanted_colors and color != "none":
                signals.append(0.85)

            if signals:
                base_score = min(1.0, max(signals))
                if vlm_status == "confirmed" and (wants_risk or wanted_tags):
                    base_score = min(1.0, base_score + 0.15)
                elif vlm_status == "refuted" and (wants_risk or wanted_tags):
                    base_score = base_score * 0.30
                scores[sid] = round(float(base_score), 4)

        return scores, row_by_scene, intents

    @classmethod
    def _d1_triage_scores_by_scene(cls, video_id: str, query: str) -> Dict[str, float]:
        """Score scenes using persisted LiquidAI d1-3B risk/behavior/color/kinematics metadata."""
        scores, _, _ = cls._compute_d1_triage_signals(video_id, query)
        return scores

    @classmethod
    def _d1_triage_frame_scores(cls, video_id: str, query: str, frames: List[Dict[str, Any]]) -> np.ndarray:
        """Localize triage boost to matching kinematic event windows [t_start-1.5, t_end+1.5]."""
        if not frames:
            return np.zeros(0, dtype=np.float32)
        scene_scores, row_by_scene, intents = cls._compute_d1_triage_signals(video_id, query)
        if not scene_scores:
            return np.zeros(len(frames), dtype=np.float32)

        wanted_tags = intents["wanted_tags"]
        wants_risk = intents["wants_risk"]

        # Pre-parse matching kinematic intervals per scene
        scene_windows: Dict[str, List[Tuple[float, float]]] = {}
        for sid, row in row_by_scene.items():
            if sid not in scene_scores:
                continue
            try:
                kin = json.loads(str(row.get("kinematics_json") or "{}"))
                kin_events = list(kin.get("events") or []) if isinstance(kin, dict) else []
            except Exception:
                kin_events = []
            if not kin_events:
                continue
            matched_events = [
                ev for ev in kin_events
                if (wanted_tags and str(ev.get("tag") or "") in wanted_tags)
                or (not wanted_tags and wants_risk)
            ]
            if matched_events:
                scene_windows[sid] = [
                    (float(ev.get("t_start", 0.0)) - 1.5, float(ev.get("t_end", 0.0)) + 1.5)
                    for ev in matched_events
                ]

        out = np.zeros(len(frames), dtype=np.float32)
        for idx, frame in enumerate(frames):
            sid = str(frame.get("scene_id") or "")
            base = scene_scores.get(sid, 0.0)
            if base <= 0.0:
                continue
            windows = scene_windows.get(sid)
            if not windows:
                out[idx] = base
            else:
                ts = float(frame.get("timestamp", 0.0))
                if any(w0 <= ts <= w1 for w0, w1 in windows):
                    out[idx] = base
                else:
                    out[idx] = round(float(base * 0.35), 4)
        return out

    @staticmethod
    def _normalize_display(signal: np.ndarray) -> np.ndarray:
        if len(signal) == 0:
            return signal
        lo, hi = float(np.min(signal)), float(np.max(signal))
        if hi <= lo + 1e-8:
            return np.zeros_like(signal, dtype=np.float32)
        return np.clip((signal - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    def _encode_query_vector(
        self,
        query: str,
        release_after: bool = False,
    ) -> Tuple[List[Tuple[str, float]], np.ndarray]:
        """Encode expanded query variants once into a unit-normalized SigLIP2 vector."""
        variants = query_expander.get_query_variants(query)
        vectors: List[np.ndarray] = []
        weights: List[float] = []
        if hasattr(self.text_encoder, "encode_texts"):
            encoded_variants = self.text_encoder.encode_texts(
                [text for text, _ in variants],
                release_after=release_after,
            )
        else:
            encoded_variants = [self.text_encoder.encode_text(text) for text, _ in variants]
            if release_after and callable(getattr(self.text_encoder, "unload", None)):
                self.text_encoder.unload()
        for (_, weight), encoded in zip(variants, encoded_variants):
            vector = np.asarray(encoded, dtype=np.float32)
            vector /= max(1e-8, float(np.linalg.norm(vector)))
            vectors.append(vector)
            weights.append(float(weight))
        qvec = np.average(np.stack(vectors), axis=0, weights=np.asarray(weights))
        qvec /= max(1e-8, float(np.linalg.norm(qvec)))
        return variants, qvec

    def _load_video_frames_projected(self, video_id: str) -> List[Dict[str, Any]]:
        """Load frames for one video using Arrow column projection when available."""
        cols = ["id", "video_id", "scene_id", "timestamp", "frame_path", "siglip2_vector", "transition_energy"]
        table = db_manager.get_table("video_frames_v2")
        try:
            search = table.search().where(f"video_id = '{video_id}'")
            if hasattr(search, "select"):
                search = search.select(cols)
            rows = search.limit(200000).to_list()
        except Exception:
            rows = self._rows(table, f"video_id = '{video_id}'", 200000)
        dim = int(settings.SIGLIP2_EMBEDDING_DIM)
        return [
            frame for frame in rows
            if frame.get("siglip2_vector") is not None and len(frame.get("siglip2_vector")) == dim
        ]

    def _is_video_compatible_v2(self, target: Dict[str, Any]) -> bool:
        """Check whether an indexed video satisfies the active v2 visual index contract."""
        vid = str(target.get("id") or "")
        if not vid:
            return False
        target_index_version = str(target.get("visual_index_version") or "")
        if target_index_version and target_index_version != settings.VISUAL_INDEX_VERSION:
            return False
        if not target_index_version:
            try:
                legacy_rows = self._rows(db_manager.get_table("video_frames"), f"video_id = '{vid}'", 1)
                if legacy_rows:
                    return False
            except Exception:
                pass
        return True

    @staticmethod
    def _cap_heatmap(values: List[float], max_bins: int = 600) -> List[float]:
        if len(values) <= max_bins or max_bins <= 0:
            return values
        idx = np.linspace(0, len(values) - 1, max_bins).round().astype(int).tolist()
        return [values[i] for i in idx]

    def search_moments(self, query: str, video_id: str, top_k: int = 5, profile: str = "fast") -> SearchResponse:
        started = time.monotonic()
        profile = profile if profile in {"fast", "accurate"} else "fast"
        top_k = max(1, min(int(top_k), 20))
        warnings: List[str] = []
        stage_latency_ms: Dict[str, float] = {}
        models_used: List[str] = [settings.SIGLIP2_MODEL_ID]
        models_attempted: List[str] = [settings.SIGLIP2_MODEL_ID]
        strategy_used = "fast"
        cache_hits: Dict[str, bool] = {}
        cascade_path: List[str] = []
        stage_status: Dict[str, str] = {}
        planner_version = ""
        accurate_deadline = started + float(settings.ACCURATE_MAX_SECONDS) if profile == "accurate" else None
        videos = self._rows(db_manager.get_table("videos"), f"id = '{video_id}'", 1)
        if not videos:
            warnings.append("video_not_found")
            return SearchResponse(query=query, video_id=video_id, moments=[], timeline_heatmap=[], total_duration=0.0,
                                  latency_ms=round((time.monotonic() - started) * 1000, 2), top_k=top_k,
                                  profile=profile, calibrated=False, index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings)
        target = videos[0]
        duration = max(0.0, float(target.get("duration_sec", 0.0)))
        target_index_version = str(target.get("visual_index_version") or "")
        if target_index_version and target_index_version != settings.VISUAL_INDEX_VERSION:
            warnings.append("reindex_required")
            return SearchResponse(query=query, video_id=video_id, moments=[], timeline_heatmap=[], total_duration=round(duration, 2),
                                  latency_ms=round((time.monotonic() - started) * 1000, 2), top_k=top_k,
                                  profile=profile, calibrated=False, index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings)
        # Older ``videos`` tables may not have the v2 metadata columns.  A
        # newly ingested video is still valid when its v2 metadata/frames are
        # present; a legacy-only video must explicitly reindex.
        if not target_index_version:
            legacy_rows = self._rows(db_manager.get_table("video_frames"), f"video_id = '{video_id}'", 1)
            if legacy_rows:
                warnings.append("reindex_required")
                return SearchResponse(query=query, video_id=video_id, moments=[], timeline_heatmap=[], total_duration=round(duration, 2),
                                      latency_ms=round((time.monotonic() - started) * 1000, 2), top_k=top_k,
                                      profile=profile, calibrated=False, index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings)
        compatibility = db_manager.visual_index_compatibility(video_id)
        if not compatibility.get("compatible", False):
            warnings.append("reindex_required")
            return SearchResponse(query=query, video_id=video_id, moments=[], timeline_heatmap=[], total_duration=round(duration, 2),
                                  latency_ms=round((time.monotonic() - started) * 1000, 2), top_k=top_k,
                                  profile=profile, calibrated=False, index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings)
        frames = self._rows(db_manager.get_table("video_frames_v2"), f"video_id = '{video_id}'", 200000)
        dim = int(settings.SIGLIP2_EMBEDDING_DIM)
        frames = [frame for frame in frames if frame.get("siglip2_vector") is not None and len(frame.get("siglip2_vector")) == dim]
        if not frames:
            warnings.append("index_empty")
            return SearchResponse(query=query, video_id=video_id, moments=[], timeline_heatmap=[], total_duration=round(duration, 2),
                                  latency_ms=round((time.monotonic() - started) * 1000, 2), top_k=top_k,
                                  profile=profile, calibrated=False, index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings)

        siglip_started = time.monotonic()
        variants, qvec = self._encode_query_vector(query, release_after=(profile == "accurate"))
        matrix = np.asarray([frame["siglip2_vector"] for frame in frames], dtype=np.float32)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
        cosine = matrix @ qvec
        visual_relevance = np.clip((cosine + 1.0) / 2.0, 0.0, 1.0)
        stage_latency_ms["siglip"] = round((time.monotonic() - siglip_started) * 1000, 2)
        stage_status["siglip"] = "success"
        if profile == "accurate":
            cascade_path.extend(["siglip:success", "siglip:unloaded"])

        # Caption BM25/FTS results are distributed only to their own scene.
        scenes = self._rows(db_manager.get_table("scenes_v2"), f"video_id = '{video_id}'", 10000)
        scene_by_id = {str(scene.get("id")): scene for scene in scenes}
        try:
            all_artifact_captions = vlm_artifact_store.caption_rows(video_id, settings.CAPTION_PRIMARY_BACKEND)
            if not all_artifact_captions and settings.CAPTION_FALLBACK_BACKEND:
                all_artifact_captions = vlm_artifact_store.caption_rows(video_id, settings.CAPTION_FALLBACK_BACKEND)
        except Exception:
            all_artifact_captions = []
        all_caption_by_scene = {str(row.get("id")): str(row.get("caption", "") or "") for row in all_artifact_captions}
        caption_rows = self._caption_rows(" ".join(text for text, _ in variants), video_id)
        caption_text_by_scene = {str(row.get("id")): str(row.get("caption", "") or "") for row in caption_rows}
        try:
            caption_metadata = vlm_artifact_store.metadata(video_id, settings.CAPTION_PRIMARY_BACKEND)
            if not caption_metadata and settings.CAPTION_FALLBACK_BACKEND:
                caption_metadata = vlm_artifact_store.metadata(video_id, settings.CAPTION_FALLBACK_BACKEND)
        except Exception:
            caption_metadata = None
        active_backend = settings.CAPTION_PRIMARY_BACKEND if (caption_metadata and caption_metadata.get("status") == "ready") else (settings.CAPTION_FALLBACK_BACKEND or settings.CAPTION_PRIMARY_BACKEND)
        caption_status = str((caption_metadata or {}).get("build_status", (caption_metadata or {}).get("status", "legacy" if (caption_rows or all_artifact_captions) else "unavailable")))
        caption_model_id = (caption_metadata or {}).get("model_id") or (get_variant(active_backend).model_id if (caption_rows or all_artifact_captions) else None)
        caption_fallback_used = bool((caption_metadata or {}).get("fallback_count", 0))
        if (caption_rows or all_artifact_captions) and caption_status == "ready":
            if caption_model_id and caption_model_id not in models_used:
                models_used.append(str(caption_model_id))
        if caption_status in {"pending", "running"}:
            warnings.append("caption_backfill_pending")
        caption_by_scene: Dict[str, float] = {}
        object_by_scene: Dict[str, float] = {}
        for row in caption_rows:
            scene_id = str(row.get("id"))
            score = float(row.get("_score", row.get("score", 0.0)) or 0.0)
            if score <= 0.0:
                score = _lexical_score(str(row.get("caption", "")), query)
            caption_by_scene[scene_id] = max(caption_by_scene.get(scene_id, 0.0), score)
            obj_score = float(row.get("_object_score", 0.0) or 0.0)
            if obj_score > 0.0:
                object_by_scene[scene_id] = max(object_by_scene.get(scene_id, 0.0), obj_score)
        caption_relevance = np.asarray([caption_by_scene.get(str(frame.get("scene_id")), 0.0) for frame in frames], dtype=np.float32)
        object_relevance = np.asarray([object_by_scene.get(str(frame.get("scene_id")), 0.0) for frame in frames], dtype=np.float32)
        triage_relevance = self._d1_triage_frame_scores(video_id, query, frames)

        visual_rank = [{"id": str(frame.get("id")), "timestamp": float(frame.get("timestamp", 0.0)), "score": float(score), "frame": frame}
                       for frame, score in zip(frames, visual_relevance)]
        caption_rank = [{"id": str(frame.get("id")), "timestamp": float(frame.get("timestamp", 0.0)), "score": float(score), "frame": frame}
                        for frame, score in zip(frames, caption_relevance) if score > 0]
        object_rank = [{"id": str(frame.get("id")), "timestamp": float(frame.get("timestamp", 0.0)), "score": float(score), "frame": frame}
                       for frame, score in zip(frames, object_relevance) if score > 0]
        triage_rank = [{"id": str(frame.get("id")), "timestamp": float(frame.get("timestamp", 0.0)), "score": float(score), "frame": frame}
                       for frame, score in zip(frames, triage_relevance) if score > 0]
        visual_rank.sort(key=lambda item: (-item["score"], item["timestamp"], item["id"]))
        caption_rank.sort(key=lambda item: (-item["score"], item["timestamp"], item["id"]))
        object_rank.sort(key=lambda item: (-item["score"], item["timestamp"], item["id"]))
        triage_rank.sort(key=lambda item: (-item["score"], item["timestamp"], item["id"]))

        tuned_visual, tuned_caption = self._fusion_weights()
        ranked_lists = {"visual": visual_rank}
        weights = {"visual": tuned_visual}
        if caption_rank:
            ranked_lists["caption"] = caption_rank
            weights["caption"] = tuned_caption
        if object_rank:
            ranked_lists["object"] = object_rank
            weights["object"] = 0.35
            weights["visual"] *= 0.70
            if "caption" in weights:
                weights["caption"] *= 0.70
        if triage_rank:
            ranked_lists["triage"] = triage_rank
            weights["triage"] = 0.20
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        fused = self.rrf.fuse(ranked_lists, weights) if len(ranked_lists) > 1 else {}

        raw_by_timestamp: Dict[float, float] = {}
        transition_by_timestamp: Dict[float, float] = {}
        visual_by_timestamp: Dict[float, float] = {}
        caption_by_timestamp: Dict[float, float] = {}
        frame_by_timestamp: Dict[float, Dict[str, Any]] = {}
        vis_min = float(np.min(visual_relevance)) if len(visual_relevance) else 0.0
        vis_span = max(1e-4, float(np.max(visual_relevance)) - vis_min) if len(visual_relevance) else 1e-4
        max_rrf = max((float(res["fused_score"]) for res in fused.values()), default=0.0) if fused else 0.0
        for frame, visual in zip(frames, visual_relevance):
            fid = str(frame.get("id"))
            ts = float(frame.get("timestamp", 0.0))
            vis_val = float(visual)
            visual_by_timestamp[ts] = vis_val
            caption_by_timestamp[ts] = float(caption_by_scene.get(str(frame.get("scene_id")), 0.0))
            transition_by_timestamp[ts] = float(frame.get("transition_energy", 0.0) or 0.0)
            frame_by_timestamp[ts] = frame
            if fused and max_rrf > 0.0 and fid in fused:
                rrf_norm = float(fused[fid]["fused_score"]) / max_rrf
                combined = 0.65 * vis_val + 0.35 * (vis_min + rrf_norm * vis_span)
            else:
                # Single-modality visual retrieval keeps raw cosine margin so
                # boundary extraction does not suffer from rank-flattening.
                combined = vis_val
            raw_by_timestamp[ts] = max(raw_by_timestamp.get(ts, -1.0), combined)
        # Keep the proposal generator identical between profiles. Accurate
        # gets its extra signal from grounding/VLM verification; it must not discard a good Fast
        # proposal merely because a second-stage verifier is unavailable.
        axis, raw_timeline = self.smoother.smooth_timeline(duration, list(raw_by_timestamp.items()), sigma=settings.TEMPORAL_GAUSSIAN_SIGMA,
                                                           resolution_hz=2, use_multiscale=False)
        display_timeline = self._normalize_display(raw_timeline)
        transition_timeline = np.interp(axis, sorted(transition_by_timestamp), [transition_by_timestamp[t] for t in sorted(transition_by_timestamp)]) if transition_by_timestamp else np.zeros_like(axis)
        boundaries = [0.0, duration]
        for scene in scenes:
            boundaries.extend([float(scene.get("t_start", 0.0)), float(scene.get("t_end", duration))])
        candidates = self.boundary_extractor.extract_multiscale_proposals(
            axis,
            display_timeline,
            raw_scores=raw_timeline,
            transition_energy=transition_timeline,
            scene_boundaries=sorted(set(boundaries)),
            z_thresh=settings.BOUNDARY_Z_THRESHOLD,
            min_peak_drop=settings.BOUNDARY_MIN_PEAK_DROP,
        )
        if not candidates:
            warnings.append("no_candidates")
        # Snapshot the profile-independent retrieval result. Accurate may add
        # CapRL Q6 evidence, but a verifier failure must never erase Fast results.
        baseline_candidates = [dict(candidate) for candidate in candidates]
        calibration_available = self._load_calibration() is not None
        if not calibration_available:
            warnings.append("calibration_missing")
        route_info = query_router.route(query) if profile == "accurate" else {"route": "fast"}
        verifier_variant = get_variant(settings.VLM_VERIFIER_BACKEND)
        if profile == "accurate":
            planner_version = str(route_info.get("planner_version", "caption-cascade-v1"))
            for candidate in candidates:
                candidate["fast_score"] = float(candidate.get("score", 0.0))

            caption_scores = sorted((float(row.get("_score", 0.0) or 0.0) for row in caption_rows), reverse=True)
            caption_margin = caption_scores[0] - caption_scores[1] if len(caption_scores) > 1 else 1.0
            semantic_required = bool(route_info.get("semantic_requirements")) or bool(route_info.get("ambiguous"))
            caption_missing = not caption_rows or not caption_scores
            should_verify_with_vlm = bool(candidates) and (
                semantic_required or caption_missing or caption_margin < 0.05
            )
            remaining_budget = max(0.0, accurate_deadline - time.monotonic()) if accurate_deadline else 0.0
            verify_limit = max(1, min(int(settings.ACCURATE_VERIFY_TOP_K), len(candidates)))
            if should_verify_with_vlm and remaining_budget >= float(settings.ACCURATE_MIN_REMAINING_SECONDS):
                for candidate in candidates[:verify_limit]:
                    midpoint = (float(candidate.get("t_start", 0.0)) + float(candidate.get("t_end", 0.0))) / 2.0
                    caption_match = next((row for row in caption_rows if float(row.get("t_start", 0.0)) <= midpoint <= float(row.get("t_end", duration))), None)
                    if caption_match:
                        candidate["caption_preview"] = str(caption_match.get("caption", "") or "")
                verifier_started = time.monotonic()
                models_attempted.append(verifier_variant.model_id)
                verifier_frames = [{"_video_path": str(target.get("filepath", ""))}] + frames
                video_fingerprint = grounding_orchestrator._video_fingerprint(video_id)
                verified_head = vlm_verifier.verify(
                    candidates[:verify_limit], verifier_frames, query,
                    budget_seconds=remaining_budget,
                    semantic_requirements=list(route_info.get("semantic_requirements", [])),
                    release_after=True,
                    video_id=video_id,
                    video_fingerprint=video_fingerprint,
                    limit_override=verify_limit,
                )
                candidates = verified_head + candidates[verify_limit:]
                warnings.extend(vlm_verifier.last_warnings)
                cache_hits.update({f"caprl_q6:{key}": value for key, value in vlm_verifier.last_cache_hits.items()})
                stage_latency_ms["caprl_q6"] = round((time.monotonic() - verifier_started) * 1000, 2)
                has_vlm_evidence = any("verifier_confidence" in item for item in candidates[:verify_limit])
                stage_status["caprl_q6"] = "verified" if has_vlm_evidence else "unavailable"
                cascade_path.extend(["caprl_q6:verified" if has_vlm_evidence else "caprl_q6:unavailable", "caprl_q6:unloaded"])
                if has_vlm_evidence:
                    if verifier_variant.model_id not in models_used:
                        models_used.append(verifier_variant.model_id)
                    warnings.append("caprl_q6_verified" if any(bool(item.get("action_present")) for item in candidates[:verify_limit]) else "caprl_q6_rejected")
            elif should_verify_with_vlm:
                stage_status["caprl_q6"] = "skipped"
                warnings.append("accurate_partial_budget")
            else:
                stage_status["caprl_q6"] = "not_needed"
                cascade_path.append("caprl_q6:not_needed")

            for candidate in candidates:
                base = float(candidate.get("fast_score", candidate.get("score", 0.0)))
                has_vlm = "verifier_confidence" in candidate
                fused_score = self._fuse_accurate_score(
                    base,
                    0.0,
                    float(candidate["verifier_confidence"]) if has_vlm else None,
                    bool(candidate.get("action_present", False)),
                )
                candidate["score"] = fused_score
                candidate["rank_score"] = fused_score

            has_vlm_evidence = any("verifier_confidence" in item for item in candidates)
            strategy_used = "caprl_q6" if has_vlm_evidence else "fast"
            if strategy_used == "fast":
                warnings.append("accurate_fallback_fast" if should_verify_with_vlm else "accurate_caption_only")

        scored: List[Tuple[float, Dict[str, Any]]] = []
        threshold: Optional[float] = None
        for candidate in candidates:
            rank_score = float(candidate.get("rank_score", candidate.get("score", 0.0)))
            display_score = float(np.clip(candidate.get("score", 0.0), 0.0, 1.0))
            probability, calibrated, artifact_threshold = self._probability(rank_score, display_score)
            threshold = artifact_threshold if artifact_threshold is not None else threshold
            candidate["probability"] = probability
            candidate["calibrated"] = calibrated
            scored.append((probability, candidate))
        if threshold is not None and scored and max(score for score, _ in scored) < threshold:
            warnings.append("no_match")
            scored = []
        scored = self._group_candidates(scored)
        # Occurrence numbering is semantic/time-based, while API ranking stays
        # probability-based. This prevents nested proposals from becoming
        # fake occurrence 1/2 results.
        occurrence_by_key: Dict[Tuple[float, float], int] = {}
        for occurrence_index, (_, candidate) in enumerate(sorted(scored, key=lambda pair: (float(pair[1].get("t_start", 0.0)), float(pair[1].get("t_end", 0.0)))), start=1):
            occurrence_by_key[(float(candidate.get("t_start", 0.0)), float(candidate.get("t_end", 0.0)))] = occurrence_index
        # Promote semantically verified moments so the UI opens on a frame
        # with explicit VLM evidence instead of leaving the useful result
        # lower in the list when stored-caption scores are close.
        scored.sort(key=lambda pair: (
            0 if pair[1].get("action_present") is True else 1 if pair[1].get("grounding_verified") else 2,
            -pair[0],
            float(pair[1].get("t_start", 0.0)),
        ))
        moments: List[MomentItem] = []
        for probability, candidate in scored[:top_k]:
            start, end = float(candidate["t_start"]), float(candidate["t_end"])
            timestamps = [ts for ts in frame_by_timestamp if start <= ts <= end]
            nearest = min(frames, key=lambda frame: abs(float(frame.get("timestamp", 0.0)) - (start + end) / 2.0), default={})
            visual = max((visual_by_timestamp.get(ts, 0.0) for ts in timestamps), default=0.0)
            caption = max((caption_by_timestamp.get(ts, 0.0) for ts in timestamps), default=0.0)
            verifier = float(candidate.get("verifier_confidence", 0.0))
            breakdown = {"visual": round(float(visual), 4), "caption": round(float(caption), 4),
                         "temporal": round(float(candidate.get("score", 0.0)), 4), "verifier": round(verifier, 4),
                         "sam": round(float(candidate.get("sam_score", 0.0)), 4)}
            scene_caption = (
                caption_text_by_scene.get(str(nearest.get("scene_id")), "")
                or all_caption_by_scene.get(str(nearest.get("scene_id")), "")
            )
            if not scene_caption and nearest.get("scene_id") in scene_by_id:
                scene_caption = str(scene_by_id[nearest["scene_id"]].get("caption", "") or "")
            if not scene_caption and all_artifact_captions:
                midpoint = (start + end) / 2.0
                match = next((row for row in all_artifact_captions if float(row.get("t_start", 0.0)) <= midpoint <= float(row.get("t_end", duration))), None)
                if match:
                    scene_caption = str(match.get("caption", "") or "")

            preview_text = scene_caption
            if scene_caption:
                try:
                    cap_data = json.loads(scene_caption)
                    if isinstance(cap_data, dict) and "summary" in cap_data and cap_data["summary"]:
                        preview_text = str(cap_data["summary"])
                except Exception:
                    pass

            moments.append(MomentItem(t_start=start, t_end=end, score=round(float(probability), 4),
                                      raw_score=round(float(candidate.get("rank_score", candidate.get("score", 0.0))), 6), display_score=round(float(candidate.get("score", 0.0)), 4),
                                      preview_frame_path=nearest.get("frame_path"), caption_preview=preview_text or None,
                                      caption_full=scene_caption or None,
                                      modality_breakdown=breakdown,
                                      occurrence_index=occurrence_by_key.get((start, end), 0),
                                      context_t_start=round(float(candidate.get("context_t_start", start)), 3),
                                      context_t_end=round(float(candidate.get("context_t_end", end)), 3),
                                      grounding_evidence=list(candidate.get("grounding_evidence", [])),
                                      verifier_evidence=(
                                          {"event_present": bool(candidate.get("action_present", False)),
                                           "confidence": round(verifier, 4),
                                           "reason": str(candidate.get("verifier_reason", "")),
                                            "model_id": verifier_variant.model_id,
                                            "raw_output": str(candidate.get("verifier_raw_output", ""))}
                                          if "verifier_confidence" in candidate else None
                                      )))
        # one heatmap value per second, derived only from display timeline
        heatmap = [round(float(display_timeline[min(len(display_timeline) - 1, int(sec * 2))]), 4) for sec in range(max(0, int(np.ceil(duration))))] if len(display_timeline) else []
        models_used = list(dict.fromkeys(models_used))
        models_attempted = list(dict.fromkeys(models_attempted))
        return SearchResponse(query=query, video_id=video_id, moments=moments, timeline_heatmap=heatmap,
                              total_duration=round(duration, 2), latency_ms=round((time.monotonic() - started) * 1000, 2),
                              top_k=top_k, profile=profile, calibrated=calibration_available,
                              index_version=settings.VISUAL_INDEX_VERSION, warnings=warnings,
                              strategy_used=strategy_used, models_used=models_used,
                              stage_latency_ms=stage_latency_ms, cache_hits=cache_hits,
                              cascade_path=cascade_path, models_attempted=models_attempted,
                              stage_status=stage_status, planner_version=planner_version,
                              caption_status=caption_status, caption_model_id=caption_model_id,
                              caption_artifact_version=settings.CAPTION_ARTIFACT_VERSION,
                              caption_fallback_used=caption_fallback_used,
                              online_verifier_used=verifier_variant.model_id in models_used and profile == "accurate",
                              online_verifier_model_id=verifier_variant.model_id if verifier_variant.model_id in models_used else None)

    def search_all_videos(self, query: str, top_k: int = 5, profile: str = "fast") -> SearchResponse:
        """Search all compatible v2 indexed videos once per query and rank globally."""
        started = time.monotonic()
        profile = profile if profile in {"fast", "accurate"} else "fast"
        top_k = max(1, min(int(top_k), 20))
        warnings: List[str] = []
        stage_latency_ms: Dict[str, float] = {}
        models_used: List[str] = [settings.SIGLIP2_MODEL_ID]
        models_attempted: List[str] = [settings.SIGLIP2_MODEL_ID]
        strategy_used = "fast"
        cache_hits: Dict[str, bool] = {}
        cascade_path: List[str] = []
        stage_status: Dict[str, str] = {}
        planner_version = ""
        accurate_deadline = started + float(settings.ACCURATE_MAX_SECONDS) if profile == "accurate" else None

        all_videos = self._rows(db_manager.get_table("videos"), None, 5000)
        compatible_videos: List[Dict[str, Any]] = []
        legacy_skipped = 0
        for vid_row in all_videos:
            if self._is_video_compatible_v2(vid_row):
                compatible_videos.append(vid_row)
            else:
                legacy_skipped += 1
        if legacy_skipped > 0:
            warnings.append("partial_legacy_skipped")

        if not compatible_videos:
            warnings.append("no_compatible_videos")
            return SearchResponse(
                query=query,
                video_id="__all__",
                scope="all",
                searched_videos_count=0,
                moments=[],
                timeline_heatmap=[],
                heatmaps_by_video={},
                total_duration=0.0,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                top_k=top_k,
                profile=profile,
                calibrated=False,
                index_version=settings.VISUAL_INDEX_VERSION,
                warnings=warnings,
            )

        siglip_started = time.monotonic()
        variants, qvec = self._encode_query_vector(query, release_after=(profile == "accurate"))
        stage_latency_ms["siglip"] = round((time.monotonic() - siglip_started) * 1000, 2)
        stage_status["siglip"] = "success"
        if profile == "accurate":
            cascade_path.extend(["siglip:success", "siglip:unloaded"])

        variant_query = " ".join(text for text, _ in variants)
        calibration_available = self._load_calibration() is not None
        if not calibration_available:
            warnings.append("calibration_missing")

        video_contexts: Dict[str, Dict[str, Any]] = {}
        global_candidates: List[Dict[str, Any]] = []
        searched_count = 0
        global_vis_peak = 0.0

        for vid_row in compatible_videos:
            vid = str(vid_row.get("id") or "")
            if not vid:
                continue
            frames = self._load_video_frames_projected(vid)
            if not frames:
                continue
            searched_count += 1
            duration = max(0.0, float(vid_row.get("duration_sec", 0.0)))
            filename = str(vid_row.get("filename") or vid)

            matrix = np.asarray([frame["siglip2_vector"] for frame in frames], dtype=np.float32)
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
            cosine = matrix @ qvec
            visual_relevance = np.clip((cosine + 1.0) / 2.0, 0.0, 1.0)
            del matrix

            scenes = self._rows(db_manager.get_table("scenes_v2"), f"video_id = '{vid}'", 10000)
            scene_by_id = {str(sc.get("id")): sc for sc in scenes}
            try:
                all_artifact_captions = vlm_artifact_store.caption_rows(vid, settings.CAPTION_PRIMARY_BACKEND)
                if not all_artifact_captions and settings.CAPTION_FALLBACK_BACKEND:
                    all_artifact_captions = vlm_artifact_store.caption_rows(vid, settings.CAPTION_FALLBACK_BACKEND)
            except Exception:
                all_artifact_captions = []
            all_caption_by_scene = {str(r.get("id")): str(r.get("caption", "") or "") for r in all_artifact_captions}
            caption_rows = self._caption_rows(variant_query, vid)
            caption_text_by_scene = {str(r.get("id")): str(r.get("caption", "") or "") for r in caption_rows}

            caption_by_scene: Dict[str, float] = {}
            object_by_scene: Dict[str, float] = {}
            for row in caption_rows:
                sid = str(row.get("id"))
                sc_score = float(row.get("_score", row.get("score", 0.0)) or 0.0)
                if sc_score <= 0.0:
                    sc_score = _lexical_score(str(row.get("caption", "")), query)
                caption_by_scene[sid] = max(caption_by_scene.get(sid, 0.0), sc_score)
                obj_score = float(row.get("_object_score", 0.0) or 0.0)
                if obj_score > 0.0:
                    object_by_scene[sid] = max(object_by_scene.get(sid, 0.0), obj_score)

            caption_relevance = np.asarray([caption_by_scene.get(str(f.get("scene_id")), 0.0) for f in frames], dtype=np.float32)
            object_relevance = np.asarray([object_by_scene.get(str(f.get("scene_id")), 0.0) for f in frames], dtype=np.float32)
            triage_relevance = self._d1_triage_frame_scores(vid, query, frames)

            # Extract proposals strictly from unnormalized visual_relevance (+ tiny timestamp collapse)
            # so per-video min-max or RRF normalization cannot inflate unrelated videos.
            raw_by_ts: Dict[float, float] = {}
            vis_by_ts: Dict[float, float] = {}
            cap_by_ts: Dict[float, float] = {}
            trans_by_ts: Dict[float, float] = {}
            slim_frames: List[Dict[str, Any]] = []

            for f_idx, (frame, vis) in enumerate(zip(frames, visual_relevance)):
                ts = float(frame.get("timestamp", 0.0))
                vis_f = float(vis)
                cap_f = float(caption_relevance[f_idx])
                tri_f = float(triage_relevance[f_idx]) if len(triage_relevance) > f_idx else 0.0
                obj_f = float(object_relevance[f_idx])
                raw_sig = float(np.clip(vis_f + 0.08 * tri_f + 0.08 * max(cap_f, obj_f), 0.0, 1.0))

                raw_by_ts[ts] = max(raw_by_ts.get(ts, -1.0), raw_sig)
                vis_by_ts[ts] = max(vis_by_ts.get(ts, -1.0), vis_f)
                cap_by_ts[ts] = max(cap_by_ts.get(ts, -1.0), cap_f)
                trans_by_ts[ts] = float(frame.get("transition_energy", 0.0) or 0.0)
                slim_frames.append({
                    "id": frame.get("id"),
                    "video_id": vid,
                    "scene_id": frame.get("scene_id"),
                    "timestamp": ts,
                    "frame_path": frame.get("frame_path"),
                })

            axis, raw_timeline = self.smoother.smooth_timeline(
                duration,
                list(raw_by_ts.items()),
                sigma=settings.TEMPORAL_GAUSSIAN_SIGMA,
                resolution_hz=2,
                use_multiscale=False,
            )
            display_timeline = self._normalize_display(raw_timeline)
            transition_timeline = (
                np.interp(axis, sorted(trans_by_ts), [trans_by_ts[t] for t in sorted(trans_by_ts)])
                if trans_by_ts
                else np.zeros_like(axis)
            )
            boundaries = [0.0, duration]
            for sc in scenes:
                boundaries.extend([float(sc.get("t_start", 0.0)), float(sc.get("t_end", duration))])
            candidates = self.boundary_extractor.extract_multiscale_proposals(
                axis,
                display_timeline,
                raw_scores=raw_timeline,
                transition_energy=transition_timeline,
                scene_boundaries=sorted(set(boundaries)),
                z_thresh=settings.BOUNDARY_Z_THRESHOLD,
                min_peak_drop=settings.BOUNDARY_MIN_PEAK_DROP,
            )

            video_peak = float(np.max(visual_relevance)) if len(visual_relevance) else 0.0
            global_vis_peak = max(global_vis_peak, video_peak)

            raw_heatmap = (
                [round(float(display_timeline[min(len(display_timeline) - 1, int(sec * 2))]), 4) for sec in range(max(0, int(np.ceil(duration))))]
                if len(display_timeline)
                else []
            )

            video_contexts[vid] = {
                "filename": filename,
                "filepath": str(vid_row.get("filepath", "")),
                "duration": duration,
                "frames": slim_frames,
                "vis_by_ts": vis_by_ts,
                "cap_by_ts": cap_by_ts,
                "scene_by_id": scene_by_id,
                "caption_text_by_scene": caption_text_by_scene,
                "all_caption_by_scene": all_caption_by_scene,
                "all_artifact_captions": all_artifact_captions,
                "caption_rows": caption_rows,
                "raw_heatmap": self._cap_heatmap(raw_heatmap, 600),
                "video_peak": video_peak,
            }

            frame_ts_arr = np.asarray([sf["timestamp"] for sf in slim_frames], dtype=np.float32)
            for cand in candidates:
                c_start = float(cand.get("t_start", 0.0))
                c_end = float(cand.get("t_end", 0.0))
                mask = (frame_ts_arr >= c_start - 0.5) & (frame_ts_arr <= c_end + 0.5)
                if not np.any(mask):
                    nearest_idx = int(np.argmin(np.abs(frame_ts_arr - (c_start + c_end) / 2.0)))
                    mask = np.zeros(len(slim_frames), dtype=bool)
                    mask[nearest_idx] = True

                vis_interval = float(np.max(visual_relevance[mask]))
                tri_interval = float(np.max(triage_relevance[mask])) if len(triage_relevance) else 0.0
                cap_obj_interval = float(np.max(np.maximum(caption_relevance[mask], object_relevance[mask])))
                comparable_score = float(np.clip(vis_interval + 0.08 * tri_interval + 0.08 * cap_obj_interval, 0.0, 1.0))

                cand["_video_id"] = vid
                cand["_video_filename"] = filename
                cand["score"] = comparable_score
                cand["rank_score"] = comparable_score
                cand["fast_score"] = comparable_score
                global_candidates.append(cand)

        if searched_count == 0:
            warnings.append("no_compatible_videos")
            return SearchResponse(
                query=query,
                video_id="__all__",
                scope="all",
                searched_videos_count=0,
                moments=[],
                timeline_heatmap=[],
                heatmaps_by_video={},
                total_duration=0.0,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                top_k=top_k,
                profile=profile,
                calibrated=calibration_available,
                index_version=settings.VISUAL_INDEX_VERSION,
                warnings=warnings,
            )

        global_candidates.sort(key=lambda c: (-float(c.get("rank_score", 0.0)), float(c.get("t_start", 0.0))))
        if not global_candidates:
            warnings.append("no_candidates")

        pool = global_candidates[: max(top_k * 4, 24)]
        verifier_variant = get_variant(settings.VLM_VERIFIER_BACKEND)

        if profile == "accurate" and pool:
            route_info = query_router.route(query)
            planner_version = str(route_info.get("planner_version", "caption-cascade-v1"))
            verify_limit = max(1, min(int(settings.ACCURATE_VERIFY_TOP_K), len(pool)))
            head = pool[:verify_limit]

            # Group top candidates by video_id because CapRLQ6VisualReranker.verify()
            # binds one decoder/cache key per video.
            groups_order: List[str] = []
            groups_by_vid: Dict[str, List[Dict[str, Any]]] = {}
            for cand in head:
                cvid = str(cand["_video_id"])
                if cvid not in groups_by_vid:
                    groups_order.append(cvid)
                    groups_by_vid[cvid] = []
                groups_by_vid[cvid].append(cand)

            verifier_started = time.monotonic()
            models_attempted.append(verifier_variant.model_id)
            verified_head: List[Dict[str, Any]] = []
            for g_idx, gvid in enumerate(groups_order):
                remaining_budget = max(0.0, accurate_deadline - time.monotonic()) if accurate_deadline else 0.0
                if remaining_budget < float(settings.ACCURATE_MIN_REMAINING_SECONDS):
                    warnings.append("accurate_partial_budget")
                    verified_head.extend(groups_by_vid[gvid])
                    continue
                ctx = video_contexts[gvid]
                verifier_frames = [{"_video_path": ctx["filepath"]}] + ctx["frames"]
                video_fingerprint = grounding_orchestrator._video_fingerprint(gvid)
                v_out = vlm_verifier.verify(
                    groups_by_vid[gvid],
                    verifier_frames,
                    query,
                    budget_seconds=remaining_budget,
                    semantic_requirements=list(route_info.get("semantic_requirements", [])),
                    release_after=(g_idx == len(groups_order) - 1),
                    video_id=gvid,
                    video_fingerprint=video_fingerprint,
                    limit_override=len(groups_by_vid[gvid]),
                )
                verified_head.extend(v_out)
                warnings.extend(vlm_verifier.last_warnings)
                cache_hits.update({f"caprl_q6:{k}": v for k, v in vlm_verifier.last_cache_hits.items()})

            pool = verified_head + pool[verify_limit:]
            stage_latency_ms["caprl_q6"] = round((time.monotonic() - verifier_started) * 1000, 2)
            has_vlm_evidence = any("verifier_confidence" in item for item in pool)
            stage_status["caprl_q6"] = "verified" if has_vlm_evidence else "unavailable"
            cascade_path.extend(["caprl_q6:verified" if has_vlm_evidence else "caprl_q6:unavailable", "caprl_q6:unloaded"])
            if has_vlm_evidence:
                strategy_used = "caprl_q6"
                if verifier_variant.model_id not in models_used:
                    models_used.append(verifier_variant.model_id)
                warnings.append("caprl_q6_verified" if any(bool(item.get("action_present")) for item in verified_head) else "caprl_q6_rejected")

            for cand in pool:
                base = float(cand.get("fast_score", cand.get("score", 0.0)))
                has_vlm = "verifier_confidence" in cand
                fused_score = self._fuse_accurate_score(
                    base,
                    0.0,
                    float(cand["verifier_confidence"]) if has_vlm else None,
                    bool(cand.get("action_present", False)),
                )
                cand["score"] = fused_score
                cand["rank_score"] = fused_score

        scored: List[Tuple[float, Dict[str, Any]]] = []
        threshold: Optional[float] = None
        for cand in pool:
            rank_score = float(cand.get("rank_score", cand.get("score", 0.0)))
            display_score = float(np.clip(cand.get("score", 0.0), 0.0, 1.0))
            probability, calibrated, artifact_threshold = self._probability(rank_score, display_score)
            threshold = artifact_threshold if artifact_threshold is not None else threshold
            cand["probability"] = probability
            cand["calibrated"] = calibrated
            scored.append((probability, cand))

        if threshold is not None and scored and max(score for score, _ in scored) < threshold:
            warnings.append("no_match")
            scored = []

        # Group overlapping proposals strictly per-video so intervals across cameras never merge.
        by_video_scored: Dict[str, List[Tuple[float, Dict[str, Any]]]] = {}
        for item in scored:
            vid = str(item[1].get("_video_id") or "")
            by_video_scored.setdefault(vid, []).append(item)

        grouped_all: List[Tuple[float, Dict[str, Any]]] = []
        occurrence_by_key: Dict[Tuple[str, float, float], int] = {}
        for vid, items in by_video_scored.items():
            grouped = self._group_candidates(items)
            for occ_idx, (_, cand) in enumerate(
                sorted(grouped, key=lambda pair: (float(pair[1].get("t_start", 0.0)), float(pair[1].get("t_end", 0.0)))),
                start=1,
            ):
                occurrence_by_key[(vid, float(cand.get("t_start", 0.0)), float(cand.get("t_end", 0.0)))] = occ_idx
            grouped_all.extend(grouped)

        grouped_all.sort(
            key=lambda pair: (
                0 if pair[1].get("action_present") is True else 1 if pair[1].get("grounding_verified") else 2,
                -pair[0],
                str(pair[1].get("_video_id") or ""),
                float(pair[1].get("t_start", 0.0)),
            )
        )

        moments: List[MomentItem] = []
        winning_vids: set[str] = set()
        for probability, cand in grouped_all[:top_k]:
            vid = str(cand.get("_video_id") or "")
            vname = str(cand.get("_video_filename") or "")
            winning_vids.add(vid)
            ctx = video_contexts[vid]
            v_frames = ctx["frames"]
            duration = ctx["duration"]
            start, end = float(cand["t_start"]), float(cand["t_end"])
            timestamps = [ts for ts in ctx["vis_by_ts"] if start <= ts <= end]
            nearest = min(v_frames, key=lambda f: abs(float(f.get("timestamp", 0.0)) - (start + end) / 2.0), default={})
            visual = max((ctx["vis_by_ts"].get(ts, 0.0) for ts in timestamps), default=0.0)
            caption = max((ctx["cap_by_ts"].get(ts, 0.0) for ts in timestamps), default=0.0)
            verifier = float(cand.get("verifier_confidence", 0.0))
            breakdown = {
                "visual": round(float(visual), 4),
                "caption": round(float(caption), 4),
                "temporal": round(float(cand.get("score", 0.0)), 4),
                "verifier": round(verifier, 4),
                "sam": 0.0,
            }
            sid = str(nearest.get("scene_id") or "")
            scene_caption = ctx["caption_text_by_scene"].get(sid, "") or ctx["all_caption_by_scene"].get(sid, "")
            if not scene_caption and sid in ctx["scene_by_id"]:
                scene_caption = str(ctx["scene_by_id"][sid].get("caption", "") or "")
            if not scene_caption and ctx["all_artifact_captions"]:
                midpoint = (start + end) / 2.0
                match = next(
                    (row for row in ctx["all_artifact_captions"] if float(row.get("t_start", 0.0)) <= midpoint <= float(row.get("t_end", duration))),
                    None,
                )
                if match:
                    scene_caption = str(match.get("caption", "") or "")

            preview_text = scene_caption
            if scene_caption:
                try:
                    cap_data = json.loads(scene_caption)
                    if isinstance(cap_data, dict) and cap_data.get("summary"):
                        preview_text = str(cap_data["summary"])
                except Exception:
                    pass

            moments.append(
                MomentItem(
                    video_id=vid,
                    video_filename=vname,
                    t_start=start,
                    t_end=end,
                    score=round(float(probability), 4),
                    raw_score=round(float(cand.get("rank_score", cand.get("score", 0.0))), 6),
                    display_score=round(float(cand.get("score", 0.0)), 4),
                    preview_frame_path=nearest.get("frame_path"),
                    caption_preview=preview_text or None,
                    caption_full=scene_caption or None,
                    modality_breakdown=breakdown,
                    occurrence_index=occurrence_by_key.get((vid, start, end), 0),
                    context_t_start=round(float(cand.get("context_t_start", start)), 3),
                    context_t_end=round(float(cand.get("context_t_end", end)), 3),
                    grounding_evidence=list(cand.get("grounding_evidence", [])),
                    verifier_evidence=(
                        {
                            "event_present": bool(cand.get("action_present", False)),
                            "confidence": round(verifier, 4),
                            "reason": str(cand.get("verifier_reason", "")),
                            "model_id": verifier_variant.model_id,
                            "raw_output": str(cand.get("verifier_raw_output", "")),
                        }
                        if "verifier_confidence" in cand
                        else None
                    ),
                )
            )

        # Build compact heatmaps strictly for videos present in final moments
        heatmaps_by_video: Dict[str, List[float]] = {}
        denom_peak = max(global_vis_peak, 1e-6)
        for vid in winning_vids:
            ctx = video_contexts[vid]
            scale = min(1.0, float(ctx["video_peak"]) / denom_peak)
            heatmaps_by_video[vid] = [round(float(v) * scale, 4) for v in ctx["raw_heatmap"]]

        top_vid = moments[0].video_id if moments else ""
        top_heatmap = heatmaps_by_video.get(top_vid, []) if top_vid else []
        top_duration = video_contexts[top_vid]["duration"] if top_vid and top_vid in video_contexts else 0.0

        models_used = list(dict.fromkeys(models_used))
        models_attempted = list(dict.fromkeys(models_attempted))
        return SearchResponse(
            query=query,
            video_id="__all__",
            scope="all",
            searched_videos_count=searched_count,
            moments=moments,
            timeline_heatmap=top_heatmap,
            heatmaps_by_video=heatmaps_by_video,
            total_duration=round(float(top_duration), 2),
            latency_ms=round((time.monotonic() - started) * 1000, 2),
            top_k=top_k,
            profile=profile,
            calibrated=calibration_available,
            index_version=settings.VISUAL_INDEX_VERSION,
            warnings=list(dict.fromkeys(warnings)),
            strategy_used=strategy_used,
            models_used=models_used,
            stage_latency_ms=stage_latency_ms,
            cache_hits=cache_hits,
            cascade_path=cascade_path,
            models_attempted=models_attempted,
            stage_status=stage_status,
            planner_version=planner_version,
            caption_status="mixed",
            online_verifier_used=verifier_variant.model_id in models_used and profile == "accurate",
            online_verifier_model_id=verifier_variant.model_id if verifier_variant.model_id in models_used else None,
        )


search_engine = HybridMomentSearchEngine()
