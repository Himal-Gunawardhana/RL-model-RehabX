from __future__ import annotations

import json
import os
import sqlite3
import uuid
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

# =======================
# Logging
# =======================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RehabX_ContextualBandit")

# =======================
# Constants & Globals
# =======================
EXERCISES = ["ELBOW_FLEX_EXT", "WRIST_SUP_PRO", "FINGER_GRIP", "COMBO_LIGHT"]
INTENSITY = ["LOW", "MED", "HIGH"]
DUR_BINS = [10, 15, 20, 25, 30]
REST_BINS = [2, 5, 8, 10]

PRESSURE_MAP = {"LOW": 65, "MED": 75, "HIGH": 90}  # mmHg
CADENCE_RPM = {
    "ELBOW_FLEX_EXT": 4,
    "WRIST_SUP_PRO": 6,
    "FINGER_GRIP": 10,
    "COMBO_LIGHT": 5
}
REPS_MIN_MAX = (8, 60)

RNG = np.random.default_rng()  # true randomness each run

EXERCISE_COMPLEXITY = {
    "FINGER_GRIP": 0.8,
    "WRIST_SUP_PRO": 1.0,
    "ELBOW_FLEX_EXT": 1.2,
    "COMBO_LIGHT": 1.5
}

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.environ.get("REHAB_LOCAL_DB", DATA_DIR / "rehab_local.db"))

# =======================
# Patient Profile
# =======================
class PatientProfile(BaseModel):
    patient_id: str
    age: int = Field(ge=10, le=100)
    max_elbow_deg: float = Field(ge=0, le=180)
    fatigue_score: float = Field(ge=0, le=10)
    stroke_since: date
    rehab_since: date
    ability_pinky: float = Field(ge=0, le=1)
    ability_ring: float = Field(ge=0, le=1)
    ability_middle: float = Field(ge=0, le=1)
    ability_index: float = Field(ge=0, le=1)
    ability_thumb: float = Field(ge=0, le=1)
    ability_wrist: float = Field(ge=0, le=1)

    @property
    def days_since_stroke(self) -> int:
        return max(0, (date.today() - self.stroke_since).days)

    @property
    def days_since_rehab(self) -> int:
        return max(0, (date.today() - self.rehab_since).days)

    @property
    def recovery_stage(self) -> str:
        d = self.days_since_stroke
        if d < 30:
            return "acute"
        elif d < 180:
            return "subacute"
        return "chronic"

    @property
    def finger_avg(self) -> float:
        arr = [
            self.ability_pinky, self.ability_ring, self.ability_middle,
            self.ability_index, self.ability_thumb
        ]
        return float(np.mean(arr))

# =======================
# Single-table DB (one row per run)
# =======================
class LocalLearningDB:
    """
    Table: rehab_events
      id TEXT PRIMARY KEY          -- run_id
      patient_id TEXT NOT NULL
      kind TEXT NOT NULL CHECK(kind IN ('prediction'))  -- keep 'prediction' for compatibility
      prediction_id TEXT NOT NULL  -- equal to id (run batch id)
      timestamp TEXT NOT NULL
      data TEXT NOT NULL           -- JSON payload for the entire run

    The JSON payload stores:
      {
        "version": "v1",
        "profile": {...},                        # inputs
        "generated": {
            "exploration": [{"schedule": [...], "score": float}, ...],
            "shortlist":   [{"schedule": [...], "score": float}, ...],
            "refined":     [{"schedule": [...], "score": float}, ...],
            "recommended": {"schedule": [...], "score": float}
        },
        "outcomes": [                             # optional, appended later (update-in-place)
            {"stage": "exploration|refined|recommended",
             "index": int or null,
             "actual_outcomes": { ... }}
        ]
      }
    """
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()
        logger.info(f"Using SQLite DB at: {self.db_path}")

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS rehab_events (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('prediction')),
                prediction_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                data TEXT NOT NULL
            )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_patient_kind_time ON rehab_events(patient_id, kind, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_prediction_id ON rehab_events(prediction_id)")
            conn.commit()

    def save_single_run(self, patient_id: str, payload: Dict) -> str:
        run_id = uuid.uuid4().hex
        ts = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO rehab_events(id, patient_id, kind, prediction_id, timestamp, data) VALUES(?,?,?,?,?,?)",
                (run_id, patient_id, "prediction", run_id, ts, json.dumps(payload, default=str)),
            )
            conn.commit()
        return run_id

    def get_patient_runs(self, patient_id: str, limit: int = 200) -> List[Dict]:
        with self._connect() as conn:
            cur = conn.execute("""
              SELECT id, prediction_id, data FROM rehab_events
              WHERE patient_id=? AND kind='prediction'
              ORDER BY timestamp DESC
              LIMIT ?
            """, (patient_id, limit))
            rows = cur.fetchall()
        out = []
        for r in rows:
            d = json.loads(r["data"])
            d["_id"] = r["id"]
            d["_prediction_id"] = r["prediction_id"]
            out.append(d)
        return out

    def update_run_outcomes(self, run_id: str, new_outcomes: List[Dict]) -> bool:
        with self._connect() as conn:
            cur = conn.execute("SELECT data FROM rehab_events WHERE id=? LIMIT 1", (run_id,))
            row = cur.fetchone()
            if not row:
                return False
            payload = json.loads(row["data"])
            if "outcomes" not in payload or not isinstance(payload["outcomes"], list):
                payload["outcomes"] = []
            # append new outcomes
            for oc in new_outcomes:
                payload["outcomes"].append(oc)
            conn.execute("UPDATE rehab_events SET data=? WHERE id=?", (json.dumps(payload, default=str), run_id))
            conn.commit()
        return True

# =======================
# Schedule utilities
# =======================
def random_block() -> Dict:
    ex = int(RNG.integers(0, len(EXERCISES)))
    it = int(RNG.integers(0, len(INTENSITY)))
    du = int(RNG.integers(0, len(DUR_BINS)))
    re = int(RNG.integers(0, len(REST_BINS)))
    exercise = EXERCISES[ex]
    intensity = INTENSITY[it]
    duration = DUR_BINS[du]
    rest = REST_BINS[re]
    return {
        "exercise": exercise,
        "intensity": intensity,
        "duration_min": duration,
        "rest_min": rest,
        "pressure_percentage": PRESSURE_MAP[intensity],
        "cadence_rpm": CADENCE_RPM[exercise],
        "repetitions": int(RNG.integers(REPS_MIN_MAX[0], REPS_MIN_MAX[1] + 1))
    }

def random_schedule(blocks_min=4, blocks_max=6) -> List[Dict]:
    n = int(RNG.integers(blocks_min, blocks_max + 1))
    return [random_block() for _ in range(n)]

def schedule_neighbors(schedule: List[Dict], n_neighbors: int = 6) -> List[List[Dict]]:
    """Small tweaked variants for local search."""
    variants = []
    for _ in range(n_neighbors):
        s = [dict(b) for b in schedule]
        idx = int(RNG.integers(0, len(s)))
        field = RNG.choice(["intensity", "duration_min", "rest_min", "exercise"])
        if field == "intensity":
            cur = INTENSITY.index(s[idx]["intensity"])
            s[idx]["intensity"] = INTENSITY[int(np.clip(cur + RNG.choice([-1, 1]), 0, len(INTENSITY) - 1))]
            s[idx]["pressure_percentage"] = PRESSURE_MAP[s[idx]["intensity"]]
        elif field == "duration_min":
            cur = DUR_BINS.index(s[idx]["duration_min"])
            s[idx]["duration_min"] = int(DUR_BINS[int(np.clip(cur + RNG.choice([-1, 1]), 0, len(DUR_BINS) - 1))])
        elif field == "rest_min":
            cur = REST_BINS.index(s[idx]["rest_min"])
            s[idx]["rest_min"] = int(REST_BINS[int(np.clip(cur + RNG.choice([-1, 1]), 0, len(REST_BINS) - 1))])
        else:
            s[idx]["exercise"] = EXERCISES[int(RNG.integers(0, len(EXERCISES)))]
            s[idx]["cadence_rpm"] = CADENCE_RPM[s[idx]["exercise"]]
        variants.append(s)
    return variants

# =======================
# Feature engineering & reward
# =======================
def summary_features(profile: PatientProfile, schedule: List[Dict]) -> np.ndarray:
    """Feature vector x in R^d (d ~ 19)."""
    # Patient context
    stage_map = {"acute": 0, "subacute": 1, "chronic": 2}
    stage_oh = np.zeros(3, dtype=float)
    stage_oh[stage_map[profile.recovery_stage]] = 1.0

    base = np.array([
        profile.age / 100.0,
        profile.max_elbow_deg / 180.0,
        profile.fatigue_score / 10.0,
        min(profile.days_since_stroke, 365) / 365.0,
        min(profile.days_since_rehab, 365) / 365.0,
        profile.ability_wrist,
        profile.finger_avg
    ], dtype=float)

    # Schedule stats
    ex_counts = np.zeros(len(EXERCISES), dtype=float)
    int_counts = np.zeros(len(INTENSITY), dtype=float)
    total_dur = 0.0
    avg_rest = 0.0
    for b in schedule:
        ex_counts[EXERCISES.index(b["exercise"])] += 1.0
        int_counts[INTENSITY.index(b["intensity"])] += 1.0
        total_dur += float(b["duration_min"])
        avg_rest += float(b["rest_min"])
    if len(schedule) > 0:
        ex_counts /= len(schedule)
        int_counts /= len(schedule)
        avg_rest /= len(schedule)

    feats = np.concatenate([
        base, stage_oh, ex_counts, int_counts,
        np.array([total_dur / 180.0, avg_rest / 10.0], dtype=float)
    ]).astype(float)
    return feats  # shape (19,)

def outcome_to_reward(actual: Dict) -> float:
    """Scalar reward combining improvements and fatigue."""
    de = float(actual.get("elbow_improvement", 0.0))
    df = float(actual.get("finger_improvement", 0.0))
    dw = float(actual.get("wrist_improvement", 0.0))
    dF = float(actual.get("fatigue_change", 0.0))
    return (
        2.0 * np.tanh(de / 3.0) +
        1.5 * np.tanh(df * 15.0) +
        1.0 * np.tanh(dw * 15.0) -
        1.5 * max(0.0, dF)        # penalize fatigue increases
    )

# =======================
# Contextual Bandit (Linear Thompson Sampling)
# =======================
@dataclass
class LinTSConfig:
    d: int
    lambda0: float = 1.0
    v2: float = 0.05
    seed: Optional[int] = None

class LinTS:
    """
    Posterior: N(theta_hat, v2 * A^-1) for Bayesian linear regression.
    Selects by sampling theta ~ posterior and ranking x^T theta.
    """
    def __init__(self, cfg: LinTSConfig):
        self.d = cfg.d
        self.lambda0 = cfg.lambda0
        self.v2 = cfg.v2
        self.rng = np.random.default_rng(cfg.seed)
        self.reset()

    def reset(self):
        self.A = self.lambda0 * np.eye(self.d)
        self.b = np.zeros(self.d, dtype=float)

    def update(self, x: np.ndarray, r: float):
        x = x.reshape(-1)
        self.A += np.outer(x, x)
        self.b += r * x

    def _posterior(self):
        A_inv = np.linalg.inv(self.A)
        mu = A_inv @ self.b
        cov = self.v2 * A_inv
        return mu, cov

    def sample_theta(self) -> np.ndarray:
        mu, cov = self._posterior()
        return self.rng.multivariate_normal(mu, cov)

    def score(self, X: np.ndarray) -> np.ndarray:
        theta = self.sample_theta()
        return X @ theta

# =======================
# Main system: single-row-per-run pipeline
# =======================
class PersonalizedScheduler:
    """
    Pipeline (one DB row per run):
      1) Generate 5–10 random schedules (exploration)
      2) Score via LinTS (trained from ALL past runs for this patient)
      3) Shortlist top-K (default 3)
      4) Create neighbors around those; rescore; pick best
      5) Save one JSON row containing inputs + all predicted schedules & scores
         (No extra rows are created in this run)
    """
    def __init__(self):
        self.db = LocalLearningDB(DB_PATH)

    # ---- Build bandit from past runs (using outcomes stored inside those rows)
    def _build_bandit_from_history(self, profile: PatientProfile) -> LinTS:
        # Determine feature dimension from a sample schedule
        d = summary_features(profile, random_schedule()).shape[0]
        bandit = LinTS(LinTSConfig(d=d, lambda0=1.0, v2=0.05))
        runs = self.db.get_patient_runs(profile.patient_id, limit=500)

        # Iterate historical outcomes and update
        for r in reversed(runs):
            outcomes = r.get("outcomes", []) or []
            gen = r.get("generated", {}) or {}
            # Build indexable pools for locating schedules referenced in outcomes
            expl = gen.get("exploration", []) or []
            refi = gen.get("refined", []) or []
            reco = gen.get("recommended", None)

            for oc in outcomes:
                stage = oc.get("stage")
                idx = oc.get("index", None)
                actual = oc.get("actual_outcomes", {})

                # Locate the schedule that produced these outcomes
                schedule = None
                if stage == "exploration" and idx is not None and 0 <= idx < len(expl):
                    schedule = expl[int(idx)].get("schedule")
                elif stage == "refined" and idx is not None and 0 <= idx < len(refi):
                    schedule = refi[int(idx)].get("schedule")
                elif stage == "recommended":
                    schedule = reco.get("schedule") if isinstance(reco, dict) else None

                if schedule:
                    x = summary_features(profile, schedule)
                    rwd = outcome_to_reward(actual)
                    bandit.update(x, rwd)

        return bandit

    # ---- One-run proposal (saves exactly one row)
    def propose_one_run(self,
                        profile: PatientProfile,
                        explore_min: int = 5,
                        explore_max: int = 10,
                        top_k: int = 3,
                        neighbors_each: int = 3) -> Dict:
        # Train from past runs
        bandit = self._build_bandit_from_history(profile)

        # Phase 1: exploration
        n = int(RNG.integers(explore_min, explore_max + 1))
        exploration_scheds = [random_schedule() for _ in range(n)]
        X_expl = np.vstack([summary_features(profile, s) for s in exploration_scheds])
        scores_expl = bandit.score(X_expl)
        # Rank & shortlist
        order = list(np.argsort(scores_expl)[::-1])
        shortlist_indices = order[:min(top_k, n)]
        shortlist = [{"schedule": exploration_scheds[i], "score": float(scores_expl[i])} for i in shortlist_indices]

        # Phase 2: refine around shortlisted seeds
        refined = []
        for item in shortlist:
            seeds_neighbors = schedule_neighbors(item["schedule"], n_neighbors=neighbors_each)
            refined.extend(seeds_neighbors)

        if refined:
            X_ref = np.vstack([summary_features(profile, s) for s in refined])
            scores_ref = bandit.score(X_ref)
            best_idx = int(np.argmax(scores_ref))
            recommended = {"schedule": refined[best_idx], "score": float(scores_ref[best_idx])}
            refined_pack = [{"schedule": s, "score": float(scores_ref[i])} for i, s in enumerate(refined)]
        else:
            # fallback to best from shortlist if neighbors empty
            best_idx = 0
            recommended = shortlist[0] if shortlist else {"schedule": exploration_scheds[order[0]], "score": float(scores_expl[order[0]])}
            refined_pack = []

        # Package exploration set with scores (aligned to original order)
        exploration_pack = [{"schedule": exploration_scheds[i], "score": float(scores_expl[i])} for i in range(n)]

        payload = {
            "version": "v1",
            "profile": profile.dict(),
            "generated": {
                "exploration": exploration_pack,
                "shortlist": shortlist,
                "refined": refined_pack,
                "recommended": recommended
            },
            "outcomes": []   # can be filled later via update_run_outcomes(...)
        }

        run_id = self.db.save_single_run(profile.patient_id, payload)
        logger.info(f"Saved single run row with id={run_id} for patient={profile.patient_id}")

        # Return summary (includes the run_id to reference later for outcome updates)
        return {
            "run_id": run_id,
            "patient_id": profile.patient_id,
            "recommended": recommended,
            "shortlist_count": len(shortlist),
            "exploration_count": n,
        }

    # ---- Update outcomes in-place (does NOT create a new row)
    def append_outcomes_to_run(self, run_id: str, outcomes: List[Dict]) -> bool:
        """
        outcomes: list of dicts with:
          {
            "stage": "exploration" | "refined" | "recommended",
            "index": int or None,
            "actual_outcomes": {
              "elbow_improvement": float,
              "finger_improvement": float,
              "wrist_improvement": float,
              "fatigue_change": float
            },
            "session_quality": Optional[float],        # optional passthrough
            "patient_feedback": Optional[str]          # optional passthrough
          }
        """
        # Store them in the same row
        ok = self.db.update_run_outcomes(run_id, outcomes)
        if not ok:
            logger.warning(f"Run not found for update: {run_id}")
            return False
        logger.info(f"Appended {len(outcomes)} outcomes to run={run_id}")
        return True

# =======================
# __main__ (demo)
# =======================
if __name__ == "__main__":
    # Example inputs (change these to create different runs; still only ONE row per run is saved)
    profile = PatientProfile(
        patient_id="P001",
        age=62,
        max_elbow_deg=142.5,
        fatigue_score=1.2,
        stroke_since=date(2024, 5, 1),
        rehab_since=date(2024, 8, 1),
        ability_pinky=0.5,
        ability_ring=0.2,
        ability_middle=0.6,
        ability_index=0.65,
        ability_thumb=0.4,
        ability_wrist=0.62,
    )

    system = PersonalizedScheduler()

    # ---- Single-run proposal (one DB row created)
    summary = system.propose_one_run(
        profile,
        explore_min=5, explore_max=10,   # 5–10 randomized schedules
        top_k=3, neighbors_each=3        # shortlist to 2–3, refine neighbors, pick best
    )

    print("Run Summary:")
    print(json.dumps(summary, indent=2))

    # NOTE:
    # If/when you have measured outcomes for tested schedules in this run,
    # call append_outcomes_to_run(run_id, outcomes_list) to store them
    # IN THE SAME ROW (no extra rows).
    #
    # Example (COMMENTED):
    # outcomes_list = [
    #     {"stage": "exploration", "index": 0,
    #      "actual_outcomes": {"elbow_improvement": 2.0, "finger_improvement": 0.05, "wrist_improvement": 0.03, "fatigue_change": 0.8}},
    #     {"stage": "recommended", "index": None,
    #      "actual_outcomes": {"elbow_improvement": 2.4, "finger_improvement": 0.06, "wrist_improvement": 0.04, "fatigue_change": 0.7}}
    # ]
    # system.append_outcomes_to_run(summary["run_id"], outcomes_list)