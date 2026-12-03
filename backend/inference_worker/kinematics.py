"""Perspective-proof ByteTrack kinematics analyzer for university hallway CCTV."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from app.inference.contracts import YoloKinematicEvent

PERSON_CLASS_ID = 0
BAG_CLASS_IDS = frozenset({24, 26, 28})  # COCO backpack, handbag, suitcase


@dataclass(frozen=True)
class KinematicsConfig:
    loiter_min_sec: float = 8.0
    solo_stationary_min_sec: float = 12.0
    pacing_ratio: float = 2.2
    pacing_min_path_bh: float = 1.5
    chat_partner_dist_bh: float = 2.0
    run_speed_bh_sec: float = 1.35
    run_min_consecutive_steps: int = 2
    bend_pre_window_sec: float = 2.5
    bend_height_ratio: float = 0.72
    bend_aspect_drop: float = 0.35
    bend_floor_tol_bh: float = 0.15
    bend_recovery_ratio: float = 0.85
    bend_max_duration_sec: float = 6.5
    fall_pre_aspect_min: float = 1.5
    fall_aspect_max: float = 0.95
    fall_hold_sec: float = 2.5
    fall_max_speed_bh_sec: float = 0.35
    bag_min_conf: float = 0.28
    # Altercation / scuffle proximity burst thresholds
    altercation_min_iou: float = 0.08
    altercation_min_steps: int = 5
    altercation_min_duration_sec: float = 1.25
    altercation_min_reversals: int = 2
    altercation_min_peak_rel_speed: float = 1.0
    altercation_time_tol_sec: float = 0.30
    altercation_max_gap_sec: float = 0.75
    bag_unattended_sec: float = 5.0
    bag_stationary_disp_ratio: float = 0.35
    bag_accompanied_dist_bh: float = 1.5
    bag_abandoned_dist_bh: float = 2.5
    stitch_max_gap_sec: float = 1.5
    stitch_max_dist_bh: float = 1.5


@dataclass
class TrackObservation:
    t_sec: float
    cx: float
    cy: float
    w: float
    h: float
    cls_id: int
    conf: float = 1.0
    track_id: int = -1

    @property
    def y_bottom(self) -> float:
        return self.cy + 0.5 * self.h

    @property
    def aspect(self) -> float:
        return self.h / max(1.0, self.w)


def _median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if n % 2 == 1 else 0.5 * float(s[mid - 1] + s[mid])


def _stitch_tracklets(
    tracks: Dict[int, List[TrackObservation]],
    cfg: KinematicsConfig,
) -> Dict[int, List[TrackObservation]]:
    """Stitch fragmented same-class tracklets across brief (<=1.5s) occlusions."""
    sorted_tids = sorted(tracks.keys(), key=lambda tid: tracks[tid][0].t_sec)
    merged: Dict[int, List[TrackObservation]] = {}
    for tid in sorted_tids:
        seq = sorted(tracks[tid], key=lambda o: o.t_sec)
        if not seq:
            continue
        first = seq[0]
        best_target = None
        best_dist = 1e9
        for cand_tid, cand_seq in merged.items():
            last = cand_seq[-1]
            if last.cls_id != first.cls_id:
                continue
            gap = first.t_sec - last.t_sec
            if gap <= 0.0 or gap > cfg.stitch_max_gap_sec:
                continue
            h_ref = max(16.0, 0.5 * (last.h + first.h))
            h_ratio = first.h / max(1.0, last.h)
            if not (0.55 <= h_ratio <= 1.85):
                continue
            dist = math.hypot(first.cx - last.cx, first.cy - last.cy)
            if dist <= cfg.stitch_max_dist_bh * h_ref and dist < best_dist:
                best_dist = dist
                best_target = cand_tid
        if best_target is not None:
            merged[best_target].extend(seq)
        else:
            merged[tid] = list(seq)
    return merged


def _nearest_person_dist_bh(
    t_sec: float,
    cx: float,
    cy: float,
    ref_h: float,
    person_tracks: Dict[int, List[TrackObservation]],
    exclude_tid: int = -1,
    time_tol: float = 0.3,
) -> float:
    best = 1e9
    for tid, seq in person_tracks.items():
        if tid == exclude_tid:
            continue
        for o in seq:
            if abs(o.t_sec - t_sec) <= time_tol:
                h_scale = max(16.0, ref_h, o.h)
                d = math.hypot(o.cx - cx, o.cy - cy) / h_scale
                if d < best:
                    best = d
    return best


def _box_iou(a: TrackObservation, b: TrackObservation) -> float:
    """Intersection-over-Union between two center-based bounding boxes."""
    ax1, ay1 = a.cx - 0.5 * a.w, a.cy - 0.5 * a.h
    ax2, ay2 = a.cx + 0.5 * a.w, a.cy + 0.5 * a.h
    bx1, by1 = b.cx - 0.5 * b.w, b.cy - 0.5 * b.h
    bx2, by2 = b.cx + 0.5 * b.w, b.cy + 0.5 * b.h
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, (a.w * a.h) + (b.w * b.h) - inter)
    return inter / union


def _detect_altercation_bursts(
    person_tracks: Dict[int, List[TrackObservation]],
    cfg: KinematicsConfig,
) -> List[YoloKinematicEvent]:
    """Detect close-overlap multi-person scuffles with repeated motion reversals."""
    tids = sorted(tid for tid, seq in person_tracks.items() if len(seq) >= cfg.altercation_min_steps)
    events: List[YoloKinematicEvent] = []
    for idx_a in range(len(tids)):
        tid_a = tids[idx_a]
        seq_a = person_tracks[tid_a]
        for idx_b in range(idx_a + 1, len(tids)):
            tid_b = tids[idx_b]
            seq_b = person_tracks[tid_b]
            # Pair time-aligned observations where boxes overlap meaningfully.
            aligned: List[Tuple[float, TrackObservation, TrackObservation, float]] = []
            j = 0
            for oa in seq_a:
                while j + 1 < len(seq_b) and abs(seq_b[j + 1].t_sec - oa.t_sec) <= abs(seq_b[j].t_sec - oa.t_sec):
                    j += 1
                ob = seq_b[j]
                if abs(ob.t_sec - oa.t_sec) > cfg.altercation_time_tol_sec:
                    continue
                iou = _box_iou(oa, ob)
                if iou >= cfg.altercation_min_iou:
                    aligned.append((0.5 * (oa.t_sec + ob.t_sec), oa, ob, iou))

            if len(aligned) < cfg.altercation_min_steps:
                continue

            segments: List[List[Tuple[float, TrackObservation, TrackObservation, float]]] = []
            cur_seg: List[Tuple[float, TrackObservation, TrackObservation, float]] = [aligned[0]]
            for item in aligned[1:]:
                if (item[0] - cur_seg[-1][0]) <= cfg.altercation_max_gap_sec:
                    cur_seg.append(item)
                else:
                    segments.append(cur_seg)
                    cur_seg = [item]
            segments.append(cur_seg)

            for seg in segments:
                if len(seg) < cfg.altercation_min_steps:
                    continue
                duration = seg[-1][0] - seg[0][0]
                if duration < cfg.altercation_min_duration_sec:
                    continue
                peak_rel_speed = 0.0
                peak_t = seg[0][0]
                reversals = 0
                prev_vx: float | None = None
                prev_vy: float | None = None
                for k in range(1, len(seg)):
                    t0, oa0, ob0, _ = seg[k - 1]
                    t1, oa1, ob1, _ = seg[k]
                    dt = t1 - t0
                    if dt <= 0.05:
                        continue
                    h_scale = max(16.0, 0.25 * (oa0.h + ob0.h + oa1.h + ob1.h))
                    vx = ((oa1.cx - ob1.cx) - (oa0.cx - ob0.cx)) / dt / h_scale
                    vy = ((oa1.cy - ob1.cy) - (oa0.cy - ob0.cy)) / dt / h_scale
                    rel_speed = math.hypot(vx, vy)
                    if rel_speed > peak_rel_speed:
                        peak_rel_speed = rel_speed
                        peak_t = t1
                    if rel_speed >= 0.20:
                        if prev_vx is not None and prev_vy is not None and (prev_vx * vx + prev_vy * vy) < 0.0:
                            reversals += 1
                        prev_vx, prev_vy = vx, vy

                if reversals < cfg.altercation_min_reversals or peak_rel_speed < cfg.altercation_min_peak_rel_speed:
                    continue
                max_iou = max(item[3] for item in seg)
                conf = round(
                    min(
                        0.95,
                        0.58
                        + 0.14 * min(1.5, max_iou * 4.0)
                        + 0.10 * min(1.5, peak_rel_speed - cfg.altercation_min_peak_rel_speed),
                    ),
                    3,
                )
                events.append(
                    YoloKinematicEvent(
                        tag="altercation_proximity_burst",
                        t_start=round(seg[0][0], 2),
                        t_end=round(seg[-1][0], 2),
                        peak_timestamp=round(peak_t, 2),
                        confidence=conf,
                        track_id=tid_a,
                        metrics={
                            "partner_track_id": float(tid_b),
                            "max_iou": round(max_iou, 3),
                            "peak_rel_speed_bh_sec": round(peak_rel_speed, 3),
                            "reversals": float(reversals),
                        },
                    )
                )
    return events


def analyze_chunk_kinematics(
    observations: Sequence[TrackObservation],
    chunk_t_start: float = 0.0,
    config: KinematicsConfig | None = None,
) -> Tuple[List[YoloKinematicEvent], Dict[str, float]]:
    """Compute perspective-proof temporal anomaly signals from ByteTrack observations."""
    cfg = config or KinematicsConfig()
    if not observations:
        return [], {
            "tracked_persons": 0.0,
            "max_dwell_sec": 0.0,
            "max_pacing_ratio": 0.0,
            "max_norm_speed": 0.0,
            "unattended_bag_sec": 0.0,
        }

    raw_tracks: Dict[int, List[TrackObservation]] = defaultdict(list)
    for obs in observations:
        if obs.track_id >= 0:
            raw_tracks[obs.track_id].append(obs)

    tracks = _stitch_tracklets(raw_tracks, cfg)
    person_tracks = {
        tid: seq for tid, seq in tracks.items() if seq and seq[0].cls_id == PERSON_CLASS_ID
    }
    bag_tracks = {
        tid: [o for o in seq if o.conf >= cfg.bag_min_conf]
        for tid, seq in tracks.items()
        if seq and seq[0].cls_id in BAG_CLASS_IDS
    }
    bag_tracks = {tid: seq for tid, seq in bag_tracks.items() if len(seq) >= 3}

    events: List[YoloKinematicEvent] = []
    max_dwell = 0.0
    max_pacing = 0.0
    max_speed = 0.0
    max_unattended_bag = 0.0

    # --- Person kinematics ---
    for tid, seq in person_tracks.items():
        if len(seq) < 3:
            continue
        dwell = seq[-1].t_sec - seq[0].t_sec
        max_dwell = max(max_dwell, dwell)
        med_h = max(16.0, _median([o.h for o in seq]))

        # 1. Running (local-height normalized XY + Z scale rate)
        step_speeds: List[Tuple[int, float]] = []
        for i in range(1, len(seq)):
            dt = seq[i].t_sec - seq[i - 1].t_sec
            if dt <= 0.05:
                continue
            h_loc = max(16.0, 0.5 * (seq[i].h + seq[i - 1].h))
            v_xy = math.hypot(seq[i].cx - seq[i - 1].cx, seq[i].cy - seq[i - 1].cy) / dt / h_loc
            v_z = abs(seq[i].h - seq[i - 1].h) / dt / h_loc
            spd = math.hypot(v_xy, 0.8 * v_z)
            step_speeds.append((i, spd))
            max_speed = max(max_speed, spd)

        run_group: List[Tuple[int, float]] = []
        for idx_s, spd in step_speeds:
            if spd >= cfg.run_speed_bh_sec:
                run_group.append((idx_s, spd))
            else:
                if len(run_group) >= cfg.run_min_consecutive_steps:
                    peak_i, peak_spd = max(run_group, key=lambda x: x[1])
                    conf = round(min(0.95, 0.60 + 0.40 * (peak_spd - cfg.run_speed_bh_sec) / 0.85), 3)
                    events.append(
                        YoloKinematicEvent(
                            tag="running_rushing",
                            t_start=round(seq[max(0, run_group[0][0] - 1)].t_sec, 2),
                            t_end=round(seq[run_group[-1][0]].t_sec, 2),
                            peak_timestamp=round(seq[peak_i].t_sec, 2),
                            confidence=conf,
                            track_id=tid,
                            metrics={"peak_speed_bh_sec": round(peak_spd, 3)},
                        )
                    )
                run_group = []
        if len(run_group) >= cfg.run_min_consecutive_steps:
            peak_i, peak_spd = max(run_group, key=lambda x: x[1])
            conf = round(min(0.95, 0.60 + 0.40 * (peak_spd - cfg.run_speed_bh_sec) / 0.85), 3)
            events.append(
                YoloKinematicEvent(
                    tag="running_rushing",
                    t_start=round(seq[max(0, run_group[0][0] - 1)].t_sec, 2),
                    t_end=round(seq[run_group[-1][0]].t_sec, 2),
                    peak_timestamp=round(seq[peak_i].t_sec, 2),
                    confidence=conf,
                    track_id=tid,
                    metrics={"peak_speed_bh_sec": round(peak_spd, 3)},
                )
            )

        # 2. Loitering & pacing (chat-filtered)
        if dwell >= cfg.loiter_min_sec and len(seq) >= 4:
            path_len = sum(
                math.hypot(seq[i].cx - seq[i - 1].cx, seq[i].cy - seq[i - 1].cy)
                for i in range(1, len(seq))
            )
            net_disp = math.hypot(seq[-1].cx - seq[0].cx, seq[-1].cy - seq[0].cy)
            pacing = path_len / max(1.0, net_disp)
            path_bh = path_len / med_h
            net_bh = net_disp / med_h
            max_pacing = max(max_pacing, pacing if path_bh >= cfg.pacing_min_path_bh else 0.0)

            if pacing >= cfg.pacing_ratio and path_bh >= cfg.pacing_min_path_bh:
                conf = round(min(0.95, 0.70 + 0.12 * (pacing - cfg.pacing_ratio)), 3)
                events.append(
                    YoloKinematicEvent(
                        tag="loitering_pacing",
                        t_start=round(seq[0].t_sec, 2),
                        t_end=round(seq[-1].t_sec, 2),
                        peak_timestamp=round(seq[len(seq) // 2].t_sec, 2),
                        confidence=conf,
                        track_id=tid,
                        metrics={"dwell_sec": round(dwell, 2), "pacing_ratio": round(pacing, 2)},
                    )
                )
            elif dwell >= cfg.solo_stationary_min_sec and net_bh <= 1.0:
                partner_hits = sum(
                    1
                    for o in seq
                    if _nearest_person_dist_bh(o.t_sec, o.cx, o.cy, o.h, person_tracks, exclude_tid=tid)
                    <= cfg.chat_partner_dist_bh
                )
                if (partner_hits / max(1, len(seq))) < 0.50:
                    conf = round(min(0.85, 0.60 + 0.02 * (dwell - cfg.solo_stationary_min_sec)), 3)
                    events.append(
                        YoloKinematicEvent(
                            tag="loitering_pacing",
                            t_start=round(seq[0].t_sec, 2),
                            t_end=round(seq[-1].t_sec, 2),
                            peak_timestamp=round(seq[len(seq) // 2].t_sec, 2),
                            confidence=conf,
                            track_id=tid,
                            metrics={"dwell_sec": round(dwell, 2), "pacing_ratio": round(pacing, 2)},
                        )
                    )

        # 3. Falling / collapse (upright -> horizontal + sustained stationary)
        fall_windows: List[Tuple[float, float]] = []
        i = 1
        while i < len(seq):
            if seq[i].aspect <= cfg.fall_aspect_max:
                pre = [
                    o for o in seq[:i] if (seq[i].t_sec - cfg.bend_pre_window_sec) <= o.t_sec <= (seq[i].t_sec - 0.2)
                ]
                if pre and max(o.aspect for o in pre) >= cfg.fall_pre_aspect_min:
                    j = i
                    while j + 1 < len(seq) and seq[j + 1].aspect <= (cfg.fall_aspect_max + 0.12):
                        dt = max(0.05, seq[j + 1].t_sec - seq[j].t_sec)
                        h_loc = max(16.0, 0.5 * (seq[j + 1].h + seq[j].h))
                        spd = math.hypot(seq[j + 1].cx - seq[j].cx, seq[j + 1].cy - seq[j].cy) / dt / h_loc
                        if spd > cfg.fall_max_speed_bh_sec:
                            break
                        j += 1
                    hold = seq[j].t_sec - seq[i].t_sec
                    if hold >= cfg.fall_hold_sec:
                        conf = round(min(0.98, 0.85 + 0.03 * (hold - cfg.fall_hold_sec)), 3)
                        events.append(
                            YoloKinematicEvent(
                                tag="falling_collapsed",
                                t_start=round(seq[max(0, i - 1)].t_sec, 2),
                                t_end=round(seq[j].t_sec, 2),
                                peak_timestamp=round(seq[i].t_sec, 2),
                                confidence=conf,
                                track_id=tid,
                                metrics={"hold_sec": round(hold, 2), "min_aspect": round(min(o.aspect for o in seq[i : j + 1]), 2)},
                            )
                        )
                        fall_windows.append((seq[max(0, i - 1)].t_sec, seq[j].t_sec))
                        i = j + 1
                        continue
            i += 1

        # 4. Bending / picking up (causal pre-window + floor-edge y_bottom stability)
        i = 1
        while i < len(seq):
            if any(a <= seq[i].t_sec <= b for a, b in fall_windows):
                i += 1
                continue
            pre = [
                o for o in seq[:i] if (seq[i].t_sec - cfg.bend_pre_window_sec) <= o.t_sec <= (seq[i].t_sec - 0.35)
            ]
            if not pre:
                i += 1
                continue
            pre_h = max(16.0, _median([o.h for o in pre]))
            pre_aspect = _median([o.aspect for o in pre])
            pre_ybot = _median([o.y_bottom for o in pre])

            floor_ok = abs(seq[i].y_bottom - pre_ybot) <= (cfg.bend_floor_tol_bh * pre_h)
            rel_h = seq[i].h / pre_h
            aspect_drop = pre_aspect - seq[i].aspect
            if floor_ok and rel_h <= cfg.bend_height_ratio and aspect_drop >= cfg.bend_aspect_drop and seq[i].aspect > cfg.fall_aspect_max:
                j = i
                min_h_idx = i
                min_rel = rel_h
                while j + 1 < len(seq) and (seq[j + 1].t_sec - seq[i].t_sec) <= cfg.bend_max_duration_sec:
                    f_ok = abs(seq[j + 1].y_bottom - pre_ybot) <= (cfg.bend_floor_tol_bh * pre_h)
                    rh = seq[j + 1].h / pre_h
                    if f_ok and rh <= (cfg.bend_height_ratio + 0.08) and seq[j + 1].aspect > cfg.fall_aspect_max:
                        j += 1
                        if rh < min_rel:
                            min_rel = rh
                            min_h_idx = j
                    else:
                        break
                post = [
                    o for o in seq[j + 1 :] if o.t_sec <= seq[j].t_sec + 3.0
                ]
                recovered = any((o.h / pre_h) >= cfg.bend_recovery_ratio for o in post)
                if recovered or (j - i + 1) >= 2:
                    conf = round(min(0.92, 0.65 + 0.60 * max(0.0, cfg.bend_height_ratio - min_rel)), 3)
                    events.append(
                        YoloKinematicEvent(
                            tag="bending_picking_up",
                            t_start=round(seq[max(0, i - 1)].t_sec, 2),
                            t_end=round(seq[min(len(seq) - 1, j + 1)].t_sec, 2),
                            peak_timestamp=round(seq[min_h_idx].t_sec, 2),
                            confidence=conf,
                            track_id=tid,
                            metrics={"min_rel_height": round(min_rel, 3), "recovered": 1.0 if recovered else 0.0},
                        )
                    )
                    i = j + 1
                    continue
            i += 1

    # --- 5. Unattended bag drop (transition-gated) ---
    for tid, seq in bag_tracks.items():
        med_h = max(12.0, _median([o.h for o in seq]))
        appeared_after_start = seq[0].t_sec > (chunk_t_start + 2.0)
        was_accompanied = any(
            _nearest_person_dist_bh(o.t_sec, o.cx, o.cy, o.h, person_tracks) <= cfg.bag_accompanied_dist_bh
            for o in seq[: max(1, len(seq) // 2)]
        )
        if not (appeared_after_start or was_accompanied):
            continue

        # Find longest trailing stationary & unattended segment
        unattended_obs: List[TrackObservation] = []
        for o in reversed(seq):
            dist_p = _nearest_person_dist_bh(o.t_sec, o.cx, o.cy, o.h, person_tracks)
            if dist_p >= cfg.bag_abandoned_dist_bh:
                unattended_obs.append(o)
            else:
                break
        if len(unattended_obs) >= 2:
            unattended_obs.reverse()
            dur = unattended_obs[-1].t_sec - unattended_obs[0].t_sec
            disp = math.hypot(
                unattended_obs[-1].cx - unattended_obs[0].cx,
                unattended_obs[-1].cy - unattended_obs[0].cy,
            )
            if dur >= cfg.bag_unattended_sec and (disp / med_h) <= cfg.bag_stationary_disp_ratio:
                max_unattended_bag = max(max_unattended_bag, dur)
                conf = round(min(0.95, 0.72 + 0.03 * (dur - cfg.bag_unattended_sec)), 3)
                events.append(
                    YoloKinematicEvent(
                        tag="unattended_bag_drop",
                        t_start=round(unattended_obs[0].t_sec, 2),
                        t_end=round(unattended_obs[-1].t_sec, 2),
                        peak_timestamp=round(unattended_obs[len(unattended_obs) // 2].t_sec, 2),
                        confidence=conf,
                        track_id=tid,
                        metrics={"unattended_sec": round(dur, 2)},
                    )
                )

    events.extend(_detect_altercation_bursts(person_tracks, cfg))

    summary = {
        "tracked_persons": float(len(person_tracks)),
        "max_dwell_sec": round(max_dwell, 2),
        "max_pacing_ratio": round(max_pacing, 2),
        "max_norm_speed": round(max_speed, 3),
        "unattended_bag_sec": round(max_unattended_bag, 2),
    }
    return events, summary
