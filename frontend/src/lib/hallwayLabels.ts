import type {
  AlertReviewEntry,
  TriageAlertItem,
  VideoKeyframeItem,
} from "./types";

export interface HallwayTagMeta {
  id: string;
  labelTh: string;
  labelEn: string;
  descTh: string;
  descEn: string;
  severity: "critical" | "high" | "medium" | "routine";
  badgeClass: string;
}

export const HALLWAY_ACTION_LABELS: Record<string, HallwayTagMeta> = {
  falling_collapsed: {
    id: "falling_collapsed",
    labelTh: "ล้ม / หมดสติ",
    labelEn: "Falling / Collapsed",
    descTh: "บุคคลเสียหลักล้มหรือนอนนิ่งบนพื้นโถงทางเดิน",
    descEn: "Person collapsed or lying motionless on hallway floor",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  fighting_or_vandalism: {
    id: "fighting_or_vandalism",
    labelTh: "ทะเลาะ / ทำลายทรัพย์สิน",
    labelEn: "Fighting / Vandalism",
    descTh: "ผลักกัน ชกต่อย ขว้างของ หรือเตะประตู/ล็อกเกอร์",
    descEn: "Shoving, physical altercation, throwing objects, or kicking doors",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  falling_or_fighting: {
    id: "falling_or_fighting",
    labelTh: "ล้ม / ทะเลาะวิวาท",
    labelEn: "Falling or Fighting",
    descTh: "เหตุฉุกเฉินบุคคลล้มลงพื้นหรือมีการปะทะทางกายภาพ",
    descEn: "Emergency fall or physical confrontation",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  unattended_bag_drop: {
    id: "unattended_bag_drop",
    labelTh: "วางกระเป๋าทิ้งไว้",
    labelEn: "Unattended Bag Drop",
    descTh: "มีคนนำกระเป๋ามาวางแล้วเดินห่างออกไปเกิน 5 วินาที",
    descEn: "Bag placed down and left unattended after owner walked away",
    severity: "high",
    badgeClass: "border-orange-500/40 bg-orange-500/15 text-orange-700 dark:text-orange-300",
  },
  peering_or_tampering: {
    id: "peering_or_tampering",
    labelTh: "แอบส่อง / ลองเปิดประตู-ตู้",
    labelEn: "Peering / Tampering",
    descTh: "แอบส่องประตูห้องเรียน จับลูกบิด หรือตรวจงัดตู้ล็อกเกอร์",
    descEn: "Peering into doorways/windows or trying handles/lockers",
    severity: "high",
    badgeClass: "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300",
  },
  object_drop_or_theft: {
    id: "object_drop_or_theft",
    labelTh: "รื้อค้น / หยิบของน่าสงสัย",
    labelEn: "Object Drop / Theft",
    descTh: "รื้อกระเป๋า วางของทิ้ง หรือหอบอุปกรณ์ออกจากพื้นที่",
    descEn: "Rummaging bags, dropping items, or carrying away equipment",
    severity: "high",
    badgeClass: "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300",
  },
  evasive_behavior: {
    id: "evasive_behavior",
    labelTh: "หลบมุม / หลบหลังเสา",
    labelEn: "Evasive / Hiding",
    descTh: "พฤติกรรมหลบซ่อนตัวหลังเสา มุมทางเดิน หรือหลบมุมกล้อง",
    descEn: "Concealing behind pillars/corners or avoiding sightlines",
    severity: "high",
    badgeClass: "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300",
  },
  physical_altercation: {
    id: "physical_altercation",
    labelTh: "ทะเลาะ / ทำร้ายร่างกาย",
    labelEn: "Physical Altercation",
    descTh: "การทำร้ายร่างกาย ชกต่อย ผลัก กระชาก หรือทุบทำลายทรัพย์สิน",
    descEn: "Hitting, kicking, pushing, grappling, or assaulting another person",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  weapon_or_threatening: {
    id: "weapon_or_threatening",
    labelTh: "อาวุธ / ท่าทางข่มขู่",
    labelEn: "Weapon / Threatening",
    descTh: "ถืออาวุธ ชี้วัตถุอันตราย ต้อนข่มขู่ หรือปล้นชิงทรัพย์",
    descEn: "Holding a weapon, intimidating, or threatening victims",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  altercation_proximity_burst: {
    id: "altercation_proximity_burst",
    labelTh: "ปะทะระยะประชิด (Kinematics)",
    labelEn: "Altercation Burst",
    descTh: "ตรวจพบการซ้อนทับระยะประชิดและแรงเหวี่ยงกลับทิศซ้ำระหว่างบุคคล",
    descEn: "Sustained close-proximity box overlap with rapid direction reversals",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  fire_or_explosion: {
    id: "fire_or_explosion",
    labelTh: "ไฟไหม้ / ควัน / ระเบิด",
    labelEn: "Fire / Explosion",
    descTh: "ตรวจพบเปลวไฟ กลุ่มควันหนา หรือแสงวาบจากการระเบิด/วางเพลิง",
    descEn: "Visible fire, flames, dense smoke, or explosion flash",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  fire_smoke_or_explosion: {
    id: "fire_smoke_or_explosion",
    labelTh: "เปลวไฟ / ควัน / ระเบิด",
    labelEn: "Fire / Smoke / Explosion",
    descTh: "ตัวตรวจจับเปลวไฟ กลุ่มควันหนา หรือเหตุเพลิงไหม้/ระเบิด",
    descEn: "Fire, flames, smoke, or explosion detector",
    severity: "critical",
    badgeClass: "border-rose-500/40 bg-rose-500/15 text-rose-700 dark:text-rose-300",
  },
  loitering_pacing: {
    id: "loitering_pacing",
    labelTh: "เดินวน / เตร็ดเตร่",
    labelEn: "Loitering / Pacing",
    descTh: "เดินวนไปมาหรือป้วนเปี้ยนคนเดียวเป็นเวลานานผิดปกติ",
    descEn: "Repeated pacing back and forth or prolonged solo loitering",
    severity: "medium",
    badgeClass: "border-yellow-500/40 bg-yellow-500/15 text-yellow-700 dark:text-yellow-300",
  },
  loitering_suspicious: {
    id: "loitering_suspicious",
    labelTh: "เดินวนน่าสงสัย",
    labelEn: "Suspicious Loitering",
    descTh: "พฤติกรรมป้วนเปี้ยนน่าสงสัยในพื้นที่",
    descEn: "Suspicious lingering in corridor",
    severity: "medium",
    badgeClass: "border-yellow-500/40 bg-yellow-500/15 text-yellow-700 dark:text-yellow-300",
  },
  running_rushing: {
    id: "running_rushing",
    labelTh: "วิ่ง / รีบเร่งผิดปกติ",
    labelEn: "Running / Rushing",
    descTh: "เคลื่อนที่เร็วผิดปกติในโถงทางเดิน",
    descEn: "Unusually fast running or rushing down the hallway",
    severity: "medium",
    badgeClass: "border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-300",
  },
  bending_picking_up: {
    id: "bending_picking_up",
    labelTh: "ก้มเก็บของ / นั่งยอง",
    labelEn: "Bending / Picking Up",
    descTh: "ก้มตัวลงใกล้พื้นหรือนั่งยองเก็บ/วางสิ่งของ",
    descEn: "Crouching or bending down near hallway floor",
    severity: "medium",
    badgeClass: "border-indigo-500/40 bg-indigo-500/15 text-indigo-700 dark:text-indigo-300",
  },
  routine_activity: {
    id: "routine_activity",
    labelTh: "กิจวัตรปกติ",
    labelEn: "Routine Activity",
    descTh: "เดินผ่านหรือยืนคุยกันตามปกติ",
    descEn: "Normal walking transit or standing conversation",
    severity: "routine",
    badgeClass: "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]",
  },
  walking_transit: {
    id: "walking_transit",
    labelTh: "เดินผ่านปกติ",
    labelEn: "Walking Transit",
    descTh: "คนเดินสัญจรผ่านปกติ",
    descEn: "Routine pedestrian walking",
    severity: "routine",
    badgeClass: "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]",
  },
  empty_corridor: {
    id: "empty_corridor",
    labelTh: "โถงว่างไม่มีคน",
    labelEn: "Empty Corridor",
    descTh: "ไม่มีความเคลื่อนไหวหรือบุคคลในฉาก",
    descEn: "Empty hallway with no visible subjects",
    severity: "routine",
    badgeClass: "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]",
  },
  vehicle_driving: {
    id: "vehicle_driving",
    labelTh: "ยานพาหนะสัญจร",
    labelEn: "Vehicle Driving",
    descTh: "รถหรือจักรยานเคลื่อนที่ผ่านตามปกติ",
    descEn: "Vehicle moving through frame",
    severity: "routine",
    badgeClass: "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]",
  },
};

export const FILTERABLE_ANOMALY_TAGS = [
  "falling_collapsed",
  "fighting_or_vandalism",
  "fire_or_explosion",
  "unattended_bag_drop",
  "peering_or_tampering",
  "object_drop_or_theft",
  "evasive_behavior",
  "loitering_pacing",
  "running_rushing",
  "bending_picking_up",
] as const;

export const ORTHOGONAL_FLAG_KEYS = [
  "peering_or_tampering",
  "object_drop_or_theft",
  "evasive_behavior",
  "physical_altercation",
  "weapon_or_threatening",
  "fire_smoke_or_explosion",
] as const;

export const BASELINE_ORTHOGONAL_FLAGS = new Set<string>([
  "peering_or_tampering",
  "object_drop_or_theft",
  "evasive_behavior",
]);

export function getHallwayTagMeta(tag: string): HallwayTagMeta {
  const key = (tag || "").trim();
  if (HALLWAY_ACTION_LABELS[key]) {
    return HALLWAY_ACTION_LABELS[key];
  }
  const readable = key.replace(/_/g, " ") || "unknown";
  return {
    id: key,
    labelTh: readable,
    labelEn: readable,
    descTh: readable,
    descEn: readable,
    severity: "routine",
    badgeClass: "border-[var(--line)] bg-[var(--bg)] text-[var(--text-muted)]",
  };
}

export interface TriageSummaryCounts {
  totalTriaged: number;
  highRisk: number;
  confirmedVlm: number;
  needsReviewVlm: number;
  refutedVlm: number;
  unverifiedVlm: number;
  byTag: Record<string, number>;
}

/**
 * Derive KPI counts over the FULL unfiltered scene list so filter toggles never zero out cards.
 */
export function computeTriageSummary(
  alerts: TriageAlertItem[],
  riskThreshold: number
): TriageSummaryCounts {
  let highRisk = 0;
  let confirmedVlm = 0;
  let needsReviewVlm = 0;
  let refutedVlm = 0;
  let unverifiedVlm = 0;
  const byTag: Record<string, number> = {};

  for (const a of alerts) {
    if ((a.fused_risk_score ?? a.d1_risk_score) >= riskThreshold) highRisk += 1;
    if (a.vlm_status === "confirmed" || a.vlm_confirmed) confirmedVlm += 1;
    else if (a.vlm_status === "needs_review") needsReviewVlm += 1;
    else if (a.vlm_status === "refuted") refutedVlm += 1;
    else unverifiedVlm += 1;

    const tagSet = new Set<string>(a.action_tags || []);
    if (a.behavior_label && !["empty_corridor", "routine_activity", "walking_transit", "vehicle_driving", "empty"].includes(a.behavior_label)) {
      tagSet.add(a.behavior_label);
    }
    tagSet.forEach((tag) => {
      byTag[tag] = (byTag[tag] || 0) + 1;
    });
  }

  return {
    totalTriaged: alerts.length,
    highRisk,
    confirmedVlm,
    needsReviewVlm,
    refutedVlm,
    unverifiedVlm,
    byTag,
  };
}

/**
 * Build a bounded (<= 600 bins) risk timeline for VideoPlayer/TimelineHeatmap.
 * Never re-spikes scenes refuted by Qwen3-VL-8B.
 */
export function buildRiskHeatmap(
  alerts: TriageAlertItem[],
  durationSec: number,
  maxBins: number = 600
): number[] {
  const effectiveDuration = Math.max(
    durationSec || 0,
    ...alerts.map((a) => Number(a.t_end || 0))
  );
  if (effectiveDuration <= 0 || alerts.length === 0) return [];

  const binCount = Math.min(maxBins, Math.max(10, Math.ceil(effectiveDuration)));
  const binSize = effectiveDuration / binCount;
  const heatmap = new Array<number>(binCount).fill(0);

  for (const alert of alerts) {
    const baseRisk = Math.min(1, Math.max(0, Number(alert.fused_risk_score ?? alert.d1_risk_score ?? 0)));
    const startBin = Math.max(0, Math.floor(alert.t_start / binSize));
    const endBin = Math.min(binCount - 1, Math.floor(alert.t_end / binSize));
    const isRefuted = alert.vlm_status === "refuted";
    const pts = alert.timeline_points;
    const kinEvents = alert.kinematics?.events || [];
    const hasTightFocus =
      !isRefuted &&
      alert.focus_t_start !== undefined &&
      alert.focus_t_end !== undefined &&
      alert.focus_t_end >= alert.focus_t_start &&
      alert.focus_t_end - alert.focus_t_start < alert.t_end - alert.t_start - 0.5;

    if (!isRefuted && pts && pts.length >= 2) {
      for (let i = startBin; i <= endBin; i++) {
        const binCenter = (i + 0.5) * binSize;
        let relScore = pts[0].score;
        if (binCenter >= pts[pts.length - 1].t) {
          relScore = pts[pts.length - 1].score;
        } else {
          for (let j = 0; j < pts.length - 1; j++) {
            if (binCenter >= pts[j].t && binCenter <= pts[j + 1].t) {
              const span = Math.max(1e-6, pts[j + 1].t - pts[j].t);
              const alpha = (binCenter - pts[j].t) / span;
              relScore = pts[j].score + alpha * (pts[j + 1].score - pts[j].score);
              break;
            }
          }
        }
        const shaped = Number((baseRisk * (0.14 + 0.86 * Math.min(1, Math.max(0, relScore)))).toFixed(4));
        if (shaped > heatmap[i]) heatmap[i] = shaped;
      }
    } else if (!isRefuted && (kinEvents.length > 0 || hasTightFocus)) {
      const floorRisk = Number((baseRisk * 0.16).toFixed(4));
      for (let i = startBin; i <= endBin; i++) {
        if (floorRisk > heatmap[i]) heatmap[i] = floorRisk;
      }
      if (kinEvents.length > 0) {
        for (const ev of kinEvents) {
          const evBoost = Math.min(1, Math.max(baseRisk, Number(ev.confidence || 0)));
          const evStart = Math.max(0, Math.floor(ev.t_start / binSize));
          const evEnd = Math.min(binCount - 1, Math.floor(ev.t_end / binSize));
          for (let i = evStart; i <= evEnd; i++) {
            if (evBoost > heatmap[i]) heatmap[i] = Number(evBoost.toFixed(4));
          }
        }
      } else if (hasTightFocus && alert.focus_t_start !== undefined && alert.focus_t_end !== undefined) {
        const fStart = Math.max(0, Math.floor(alert.focus_t_start / binSize));
        const fEnd = Math.min(binCount - 1, Math.floor(alert.focus_t_end / binSize));
        for (let i = fStart; i <= fEnd; i++) {
          if (baseRisk > heatmap[i]) heatmap[i] = Number(baseRisk.toFixed(4));
        }
      }
    } else {
      for (let i = startBin; i <= endBin; i++) {
        if (baseRisk > heatmap[i]) heatmap[i] = Number(baseRisk.toFixed(4));
      }
    }
  }

  return heatmap;
}

/**
 * Resolve the nearest keyframe thumbnail URL from already-loaded video keyframes.
 */
export function findNearestKeyframeUrl(
  keyframes: VideoKeyframeItem[],
  targetTime: number
): string | null {
  if (!keyframes || keyframes.length === 0) return null;
  let best = keyframes[0];
  let bestDist = Math.abs(best.timestamp - targetTime);
  for (let i = 1; i < keyframes.length; i++) {
    const dist = Math.abs(keyframes[i].timestamp - targetTime);
    if (dist < bestDist) {
      bestDist = dist;
      best = keyframes[i];
    }
  }
  return best.thumbnail_url || best.frame_path || null;
}

/**
 * Determine the primary seek interval for an alert: prefer exact kinematic event bounds
 * when present so operators jump directly to the action instead of a 30s scene start.
 */
export function getAlertFocusInterval(alert: TriageAlertItem): [number, number] {
  if (
    alert.focus_t_start !== undefined &&
    alert.focus_t_end !== undefined &&
    Number.isFinite(alert.focus_t_start) &&
    Number.isFinite(alert.focus_t_end) &&
    alert.focus_t_end >= alert.focus_t_start
  ) {
    return [alert.focus_t_start, alert.focus_t_end];
  }
  const events = alert.kinematics?.events;
  if (events && events.length > 0) {
    const primary = [...events].sort((a, b) => (b.confidence || 0) - (a.confidence || 0))[0];
    if (Number.isFinite(primary.t_start) && Number.isFinite(primary.t_end) && primary.t_end >= primary.t_start) {
      return [Math.max(alert.t_start, primary.t_start - 0.5), Math.min(alert.t_end, primary.t_end + 0.5)];
    }
  }
  return [alert.t_start, alert.t_end];
}

// Lightweight client-side operator review persistence (zero backend sidecar / locking risk)
const REVIEW_STORAGE_KEY = "vmr_alert_reviews_v1";

export function loadAlertReviews(videoId: string): Record<string, AlertReviewEntry> {
  if (typeof window === "undefined" || !videoId) return {};
  try {
    const raw = window.localStorage.getItem(REVIEW_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, Record<string, AlertReviewEntry>>;
    return parsed?.[videoId] || {};
  } catch {
    return {};
  }
}

export function saveAlertReview(
  videoId: string,
  sceneId: string,
  entry: AlertReviewEntry
): Record<string, AlertReviewEntry> {
  if (typeof window === "undefined" || !videoId || !sceneId) return {};
  try {
    const raw = window.localStorage.getItem(REVIEW_STORAGE_KEY);
    const parsed = (raw ? JSON.parse(raw) : {}) as Record<string, Record<string, AlertReviewEntry>>;
    const videoReviews = { ...(parsed[videoId] || {}), [sceneId]: entry };
    parsed[videoId] = videoReviews;
    window.localStorage.setItem(REVIEW_STORAGE_KEY, JSON.stringify(parsed));
    return videoReviews;
  } catch {
    return {};
  }
}

export function clearAlertReviews(videoId: string): void {
  if (typeof window === "undefined" || !videoId) return;
  try {
    const raw = window.localStorage.getItem(REVIEW_STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as Record<string, Record<string, AlertReviewEntry>>;
    if (parsed && videoId in parsed) {
      delete parsed[videoId];
      window.localStorage.setItem(REVIEW_STORAGE_KEY, JSON.stringify(parsed));
    }
  } catch {}
}
