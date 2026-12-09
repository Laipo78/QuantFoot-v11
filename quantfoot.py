"""
QuantFoot v11 — Moteur agentique (CS221 : BN, Learning, Games, Logic, MDP, LLM, Society)
Sous-agents : DataAgent, ModelAgent, DecisionAgent, LLMAgent orchestrés par QuantFootAgent.
Dépendances : requests uniquement (Poisson pur Python, OpenRouter via HTTP).
Nom de fichier attendu : quantfoot.py (ou quantfoot_v11.py, l'import de app.py est tolérant).
"""
import os
import json
import time
import math
import hashlib
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = BASE_DIR / "cache"; CACHE_DIR.mkdir(exist_ok=True)
LEARN_DIR = BASE_DIR / "learning"; LEARN_DIR.mkdir(exist_ok=True)
LOG_DIR = BASE_DIR / "logs"; LOG_DIR.mkdir(exist_ok=True)

TTL_EMPTY = 60       # réponse vide = incertitude temporaire
TTL_NORMAL = 3600    # données match
TTL_LONG = 86400     # bilans saison stables


# ═══════════════════════════════════════════════════════════════
# CS221 SOCIETY — Traçabilité complète de chaque décision
# ═══════════════════════════════════════════════════════════════

@dataclass
class TraceLog:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent: str = ""
    action: str = ""
    data: Dict = field(default_factory=dict)
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self) -> Dict:
        return {"timestamp": self.timestamp, "agent": self.agent, "action": self.action,
                "data": self.data, "confidence": self.confidence, "reasoning": self.reasoning}


class TraceManager:
    def __init__(self):
        self.traces: List[TraceLog] = []

    def log(self, agent, action, data=None, confidence=0.0, reasoning=""):
        self.traces.append(TraceLog(agent=agent, action=action, data=data or {},
                                    confidence=confidence, reasoning=reasoning))
        self.traces = self.traces[-500:]

    def last(self, n=25):
        return [t.to_dict() for t in self.traces[-n:]]

    def save(self, filename=None):
        filename = filename or f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        p = LOG_DIR / filename
        p.write_text(json.dumps([t.to_dict() for t in self.traces], indent=2,
                                ensure_ascii=False), encoding="utf-8")
        return p

    def clear(self):
        self.traces.clear()


# ═══════════════════════════════════════════════════════════════
# CS221 MDP + AUTOMATIQUE — Contrôleur de récupération & régulation
# ═══════════════════════════════════════════════════════════════

@dataclass
class MDPState:
    cache_valid: bool = False
    api_available: bool = True
    quota_remaining: int = 7500


class MDPPolicy:
    """Politique greedy sur reward : cache=10 > api=8 > fallback=5 > skip=0."""
    REWARDS = {"use_cache": 10.0, "fetch_api": 8.0, "use_fallback": 5.0, "skip": 0.0}

    def optimal(self, s: MDPState) -> str:
        if s.cache_valid:
            return "use_cache"
        if s.api_available and s.quota_remaining > 10:
            return "fetch_api"
        return "skip"


# ═══════════════════════════════════════════════════════════════
# CS221 LOGIC — Garde-fous formels (vérifications déductives)
# ═══════════════════════════════════════════════════════════════

class LogicGuard:
    @staticmethod
    def probabilities_sum_to_one(probs, tol_pct=2.0):
        total = sum(probs.get(k, 0.0) for k in ("1", "N", "2"))
        if abs(total - 100.0) > tol_pct:
            return False, f"Somme 1N2 = {total:.2f}% (attendu ~100%)"
        return True, "OK"

    @staticmethod
    def value_bet_coherent(model_prob_pct, odd):
        if odd <= 1.0:
            return False, "Cote <= 1 invalide"
        if model_prob_pct <= 100.0 / odd:
            return False, f"Modèle {model_prob_pct:.1f}% <= implicite {100.0/odd:.1f}%"
        return True, "OK"

    @staticmethod
    def stake_within_bankroll(stake, bankroll):
        if bankroll <= 0:
            return False, "Bankroll nulle"
        if stake < 0 or stake > bankroll:
            return False, f"Mise {stake} hors [0, {bankroll}]"
        return True, "OK"

    @staticmethod
    def bookmaker_margin(odds):
        """Non-arbitrage : somme des probabilités implicites > 1 ⇒ marge > 0."""
        if not odds or not all(k in odds for k in ("1", "N", "2")):
            return None
        s = sum(1.0 / odds[k] for k in ("1", "N", "2"))
        return round((s - 1.0) * 100.0, 2)


# ═══════════════════════════════════════════════════════════════
# DATA AGENT — Sous-agent données (cache + MDP + retry régulé)
# ═══════════════════════════════════════════════════════════════

class DataAgent:
    BASE_URL = "https://v3.football.api-sports.io"

    def __init__(self, api_key, trace):
        self.api_key = api_key
        self.trace = trace
        self.session = requests.Session()
        self.session.headers.update({"x-apisports-key": api_key})
        self.quota_remaining = 7500
        self.quota_total = 7500
        self.last_errors: List[str] = []
        self.mdp = MDPPolicy()

    def _push_error(self, msg):
        self.last_errors.append(msg[:100])
        self.last_errors = self.last_errors[-10:]

    def _cache_key(self, endpoint, params):
        return hashlib.md5(f"{endpoint}:{json.dumps(params, sort_keys=True)}".encode()).hexdigest()

    def _load_cache(self, key):
        cf, mf = CACHE_DIR / f"{key}.json", CACHE_DIR / f"{key}.meta"
        if not cf.exists() or not mf.exists():
            return None
        try:
            meta = json.loads(mf.read_text())
            if time.time() - meta.get("timestamp", 0) > meta.get("ttl", 0):
                return None
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_cache(self, key, data, ttl):
        try:
            (CACHE_DIR / f"{key}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            (CACHE_DIR / f"{key}.meta").write_text(json.dumps({"timestamp": time.time(), "ttl": ttl}))
        except Exception as e:
            self._push_error(f"cache_save: {e}")

    def purge_cache(self):
        n = 0
        for f in list(CACHE_DIR.glob("*.json")) + list(CACHE_DIR.glob("*.meta")):
            try:
                f.unlink(); n += 1
            except Exception:
                pass
        return n

    def status(self):
        """/status n'est pas décompté du quota : test de santé de la clé."""
        data, stt = self._request("status", {}, ttl=300)
        if not data or stt.startswith("error"):
            return False, {"error": stt}
        r = data.get("response", {}) or {}
        sub, req = r.get("subscription", {}) or {}, r.get("requests", {}) or {}
        return True, {"plan": sub.get("plan"), "active": sub.get("active"),
                      "used": req.get("current"), "limit_day": req.get("limit_day")}

    def _request(self, endpoint, params=None, ttl=TTL_NORMAL):
        """MDP + retry avec backoff exponentiel (régulation sur 429/5xx)."""
        params = params or {}
        key = self._cache_key(endpoint, params)
        cached = self._load_cache(key)
        action = self.mdp.optimal(MDPState(cache_valid=cached is not None,
                                           api_available=bool(self.api_key),
                                           quota_remaining=self.quota_remaining))
        if action == "use_cache":
            self.trace.log("DataAgent", endpoint, {"action": "cache"}, 1.0, "Cache valide (reward 10)")
            return cached, "cache"
        if action == "skip":
            self.trace.log("DataAgent", endpoint, {"action": "skip"}, 0.0, "Quota/clé indisponible")
            return None, "error:skip"

        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(f"{self.BASE_URL}/{endpoint}", params=params, timeout=15)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                break
            except Exception as e:
                if attempt == 2:
                    self._push_error(f"{endpoint}: {e}")
                    return None, f"error:{e}"
                time.sleep(2 ** attempt)

        try:
            if "x-ratelimit-requests-remaining" in resp.headers:
                self.quota_remaining = int(resp.headers["x-ratelimit-requests-remaining"])
            if "x-ratelimit-requests-limit" in resp.headers:
                self.quota_total = int(resp.headers["x-ratelimit-requests-limit"])
            if resp.status_code >= 400:
                self._push_error(f"{endpoint}: HTTP {resp.status_code}")
                return None, f"error:HTTP{resp.status_code}"
            data = resp.json()
            if data.get("errors"):
                self._push_error(f"{endpoint}: {str(data['errors'])[:60]}")
                return None, "error:api"
            response = data.get("response")
            empty = response is None or (isinstance(response, (list, dict)) and len(response) == 0)
            self._save_cache(key, data, TTL_EMPTY if empty else ttl)
            self.trace.log("DataAgent", endpoint, {"action": "api", "empty": empty},
                           0.5 if empty else 1.0, "Appel API (reward 8)")
            return data, "empty" if empty else "success"
        except Exception as e:
            self._push_error(f"{endpoint}: {e}")
            return None, f"error:{e}"

    # ── Endpoints métier ──
    def get_fixtures(self, **params):
        data, _ = self._request("fixtures", params)
        return (data or {}).get("response", []) or []

    def get_fixture_statistics(self, fixture_id):
        """SEULE source de possession / tirs cadrés / corners dans l'API."""
        data, status = self._request("fixtures/statistics", {"fixture": fixture_id})
        if not data or status == "empty":
            return {}
        out = {}
        for ts in data.get("response", []) or []:
            tid = (ts.get("team") or {}).get("id")
            if not tid:
                continue
            stats = {}
            for s in ts.get("statistics", []) or []:
                name, val = s.get("type"), s.get("value")
                if name and val is not None:
                    if isinstance(val, str) and "%" in val:
                        try:
                            val = float(val.replace("%", ""))
                        except ValueError:
                            pass
                    stats[name] = val
            out[tid] = stats
        return out

    def get_team_season_statistics(self, team_id, league_id, season):
        for s in (season, season - 1, season + 1):
            data, status = self._request("teams/statistics",
                                         {"team": team_id, "league": league_id, "season": s},
                                         ttl=TTL_LONG)
            if not data or status == "empty":
                continue
            r = data.get("response")
            if not isinstance(r, dict):
                continue
            fx = r.get("fixtures", {}) or {}
            if (fx.get("played") or {}).get("total", 0) < 1:
                continue
            g = r.get("goals", {}) or {}
            return {
                "matches_played": fx["played"]["total"],
                "wins": (fx.get("wins") or {}).get("total", 0),
                "draws": (fx.get("draws") or {}).get("total", 0),
                "losses": (fx.get("loses") or {}).get("total", 0),
                "goals_for_avg": float((g.get("for") or {}).get("average", {}).get("total", 0) or 0),
                "goals_against_avg": float((g.get("against") or {}).get("average", {}).get("total", 0) or 0),
                "form": r.get("form", ""),
                "clean_sheets": (fx.get("clean_sheet") or {}).get("total", 0),
                "failed_to_score": (fx.get("failed_to_score") or {}).get("total", 0),
                "season_used": s,
            }
        return None

    def get_head_to_head(self, t1, t2, last=5):
        data, _ = self._request("fixtures/headtohead", {"h2h": f"{t1}-{t2}", "last": last})
        return (data or {}).get("response", []) or []

    def get_injuries(self, fixture_id):
        data, _ = self._request("injuries", {"fixture": fixture_id})
        return (data or {}).get("response", []) or []

    def get_odds(self, fixture_id):
        data, _ = self._request("odds", {"fixture": fixture_id})
        return (data or {}).get("response", []) or []

    def get_team_profile(self, team_id, n_matches=3):
        fixtures = self.get_fixtures(team=team_id, status="FT", last=n_matches * 2)
        finished = [f for f in fixtures
                    if (f.get("fixture", {}).get("status", {}).get("short") == "FT")][:n_matches]
        if not finished:
            return None
        all_stats = []
        for fx in finished:
            fid = (fx.get("fixture") or {}).get("id")
            if fid:
                ts = self.get_fixture_statistics(fid).get(team_id)
                if ts:
                    all_stats.append(ts)
        if not all_stats:
            return None

        def avg(k):
            vals = [s.get(k) for s in all_stats if isinstance(s.get(k), (int, float))]
            return round(sum(vals) / len(vals), 1) if vals else None

        return {"possession_avg": avg("Ball Possession"),
                "shots_avg": avg("Total Shots"),
                "shots_on_target_avg": avg("Shots on Goal"),
                "corners_avg": avg("Corner Kicks"),
                "fouls_avg": avg("Fouls"),
                "yellow_cards_avg": avg("Yellow Cards"),
                "n_matches_analyzed": len(all_stats)}


# ═══════════════════════════════════════════════════════════════
# POISSON pur Python (zéro dépendance lourde)
# ═══════════════════════════════════════════════════════════════

def poisson_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def poisson_predict(h_att, a_def, a_att, h_def, home_adv=1.15, max_goals=7):
    lh = max(0.1, h_att * a_def * home_adv)
    la = max(0.1, a_att * h_def)
    p1 = pn = p2 = pu = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson_pmf(i, lh) * poisson_pmf(j, la)
            if i > j: p1 += p
            elif i == j: pn += p
            else: p2 += p
            if i + j < 2.5: pu += p
    return {"1": round(p1 * 100, 2), "N": round(pn * 100, 2), "2": round(p2 * 100, 2),
            "under25": round(pu * 100, 2), "over25": round((1 - pu) * 100, 2),
            "lambda_home": round(lh, 2), "lambda_away": round(la, 2)}


# ═══════════════════════════════════════════════════════════════
# CS221 BN — Fusion bayésienne avec evidence weighting
# ═══════════════════════════════════════════════════════════════

DEFAULT_WEIGHTS = {"poisson": 0.40, "profile": 0.25, "h2h": 0.15, "injuries": 0.20}


class BayesianNetwork:
    def __init__(self, weights=None):
        self.weights = dict(weights or DEFAULT_WEIGHTS)

    def combine(self, sources, confidences=None):
        confidences = confidences or {}
        acc = {"1": 0.0, "N": 0.0, "2": 0.0}
        wsum = 0.0
        for name, probs in sources.items():
            w = self.weights.get(name, 0.0) * float(confidences.get(name, 1.0))
            if w <= 0 or not probs:
                continue
            for k in acc:
                acc[k] += w * (probs.get(k, 0.0) / 100.0)
            wsum += w
        if wsum <= 0:
            return {"1": 33.33, "N": 33.33, "2": 33.34}
        out = {k: round(v / wsum * 100, 2) for k, v in acc.items()}
        total = sum(out.values())
        if abs(total - 100.0) > 0.5:
            out = {k: round(v / total * 100, 2) for k, v in out.items()}
        return out


# ═══════════════════════════════════════════════════════════════
# CS221 LEARNING — Boucle de rétroaction (log-loss par source)
# ═══════════════════════════════════════════════════════════════

class LearningModule:
    def __init__(self):
        self.pred_file = LEARN_DIR / "predictions.json"
        self.weight_file = LEARN_DIR / "weights.json"

    def _load(self):
        if not self.pred_file.exists():
            return []
        try:
            return json.loads(self.pred_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save(self, preds):
        self.pred_file.write_text(json.dumps(preds, indent=2, ensure_ascii=False), encoding="utf-8")

    def record_prediction(self, fixture_id, combined, sources):
        preds = self._load()
        preds.append({"fixture_id": fixture_id, "timestamp": datetime.now().isoformat(),
                      "combined": combined, "sources": sources, "actual": None})
        self._save(preds[-500:])

    def mark_result(self, fixture_id, actual):
        preds = self._load()
        for p in preds:
            if p["fixture_id"] == fixture_id and p.get("actual") is None:
                p["actual"] = actual
                self._save(preds)
                return True
        return False

    def pending(self):
        return [p for p in self._load() if p.get("actual") is None]

    def update_weights(self):
        """Minimise log-loss par source ; poids ∝ vraisemblance, avec plancher (lissage)."""
        completed = [p for p in self._load() if p.get("actual")]
        if len(completed) < 10:
            return dict(DEFAULT_WEIGHTS)
        scores = {}
        for name in DEFAULT_WEIGHTS:
            lls = []
            for p in completed:
                probs = (p.get("sources") or {}).get(name)
                if not probs:
                    continue
                p_act = min(max(probs.get(p["actual"], 0.0) / 100.0, 1e-3), 1 - 1e-3)
                lls.append(-math.log(p_act))
            if lls:
                scores[name] = math.exp(-(sum(lls) / len(lls)))
        if not scores or sum(scores.values()) <= 0:
            return dict(DEFAULT_WEIGHTS)
        floor = 0.05 * max(scores.values())
        scores = {k: max(v, floor) for k, v in scores.items()}
        total = sum(scores.values())
        weights = {k: round(v / total, 4) for k, v in scores.items()}
        self.weight_file.write_text(json.dumps(weights, indent=2))
        return weights

    def load_weights(self):
        if self.weight_file.exists():
            try:
                return json.loads(self.weight_file.read_text())
            except Exception:
                pass
        return dict(DEFAULT_WEIGHTS)


# ═══════════════════════════════════════════════════════════════
# MODEL AGENT — construit les sources puis fusionne (BN)
# ═══════════════════════════════════════════════════════════════

class ModelAgent:
    def __init__(self, trace, weights):
        self.trace = trace
        self.bn = BayesianNetwork(weights)
        self.logic = LogicGuard()

    def analyze(self, fixture, data):
        home_id = fixture["teams"]["home"]["id"]
        away_id = fixture["teams"]["away"]["id"]
        sources, confs = {}, {}

        bh, ba = data.get("bilan_home"), data.get("bilan_away")
        if bh and ba:
            src = poisson_predict(max(bh["goals_for_avg"], 0.3), max(ba["goals_against_avg"], 0.3),
                                  max(ba["goals_for_avg"], 0.3), max(bh["goals_against_avg"], 0.3))
            sources["poisson"] = {k: src[k] for k in ("1", "N", "2")}
            confs["poisson"] = 0.8
            self.trace.log("ModelAgent", "poisson", src, 0.8,
                           f"λ={src['lambda_home']}/{src['lambda_away']}")

        ph, pa = data.get("profil_home"), data.get("profil_away")
        if ph and pa and ph.get("possession_avg") is not None and pa.get("possession_avg") is not None:
            d_poss = (ph["possession_avg"] - pa["possession_avg"]) / 100.0
            eff_h = (ph.get("shots_on_target_avg") or 0) / max(ph.get("shots_avg") or 1, 1)
            eff_a = (pa.get("shots_on_target_avg") or 0) / max(pa.get("shots_avg") or 1, 1)
            d_eff = eff_h - eff_a
            raw = {"1": 0.34 + 0.30 * d_poss + 0.10 * d_eff,
                   "N": 0.30,
                   "2": 0.34 - 0.30 * d_poss - 0.10 * d_eff}
            raw = {k: max(v, 0.05) for k, v in raw.items()}
            tot = sum(raw.values())
            sources["profile"] = {k: round(v / tot * 100, 2) for k, v in raw.items()}
            confs["profile"] = 0.6
            self.trace.log("ModelAgent", "profile", sources["profile"], 0.6,
                           f"Δposs={d_poss:+.2f}, Δefficacité={d_eff:+.2f}")

        h2h = data.get("h2h") or []
        if h2h:
            w = {"1": 0, "N": 0, "2": 0}
            for m in h2h:
                g = m.get("goals") or {}
                hg, ag = g.get("home") or 0, g.get("away") or 0
                if (m.get("teams", {}).get("home", {}) or {}).get("id") == home_id:
                    w["1" if hg > ag else "N" if hg == ag else "2"] += 1
                else:
                    w["2" if hg > ag else "N" if hg == ag else "1"] += 1
            tot = sum(w.values()) or 1
            sources["h2h"] = {k: round(v / tot * 100, 2) for k, v in w.items()}
            confs["h2h"] = 0.7
            self.trace.log("ModelAgent", "h2h", sources["h2h"], 0.7, f"{len(h2h)} confrontations")

        inj = data.get("injuries") or []
        if inj:
            nh = sum(1 for i in inj if (i.get("team") or {}).get("id") == home_id)
            na = sum(1 for i in inj if (i.get("team") or {}).get("id") == away_id)
            pen_h, pen_a = min(0.20, nh * 0.05), min(0.20, na * 0.05)
            raw = {"1": max(0.05, 0.34 - pen_h + pen_a), "N": 0.30,
                   "2": max(0.05, 0.34 + pen_h - pen_a)}
            tot = sum(raw.values())
            sources["injuries"] = {k: round(v / tot * 100, 2) for k, v in raw.items()}
            confs["injuries"] = 0.75
            self.trace.log("ModelAgent", "injuries", sources["injuries"], 0.75,
                           f"absents home={nh} away={na}")

        combined = self.bn.combine(sources, confs)
        ok, msg = self.logic.probabilities_sum_to_one(combined)
        if not ok:
            self.trace.log("ModelAgent", "logic_violation", {"msg": msg}, 0.0, "Garde-fou Logic déclenché")
        confidence = 0.6 + 0.1 * min(len(sources), 4)
        self.trace.log("ModelAgent", "bn_fusion",
                       {"combined": combined, "n_sources": len(sources)}, confidence,
                       f"Fusion de {len(sources)} sources, poids={self.bn.weights}")
        return {"probabilities": combined, "sources": sources,
                "poisson": sources.get("poisson"), "confidence": round(confidence, 2)}


# ═══════════════════════════════════════════════════════════════
# CS221 GAMES — EV, Kelly fractionnaire, contrôle d'exposition
# ═══════════════════════════════════════════════════════════════

class DecisionAgent:
    def __init__(self, trace, kelly_fraction=0.25, max_stake_pct=5.0, max_exposure_pct=10.0):
        self.trace = trace
        self.logic = LogicGuard()
        self.kelly_fraction = kelly_fraction
        self.max_stake_pct = max_stake_pct
        self.max_exposure_pct = max_exposure_pct

    def expected_value(self, prob_pct, odd):
        return (prob_pct / 100.0) * odd - 1.0

    def kelly_stake(self, prob_pct, odd, bankroll):
        b = odd - 1.0
        p = prob_pct / 100.0
        if b <= 0:
            return 0.0
        f = max(0.0, (b * p - (1 - p)) / b) * self.kelly_fraction
        return round(min(bankroll * f, bankroll * self.max_stake_pct / 100.0), 2)

    def evaluate(self, probs, odds, bankroll):
        bets = []
        for outcome in ("1", "N", "2"):
            if outcome not in odds or outcome not in probs:
                continue
            odd, prob = odds[outcome], probs[outcome]
            ev = self.expected_value(prob, odd)
            ok, _ = self.logic.value_bet_coherent(prob, odd)
            if ev > 0 and ok:
                stake = self.kelly_stake(prob, odd, bankroll)
                ok_s, _ = self.logic.stake_within_bankroll(stake, bankroll)
                bets.append({"outcome": outcome, "model_prob": prob,
                             "implied_prob": round(100.0 / odd, 2), "odd": odd,
                             "edge": round(prob - 100.0 / odd, 2), "ev": round(ev, 4),
                             "stake": stake if ok_s else 0.0,
                             "recommendation": "💰 BET" if ev > 0.05 else "🤔 CONSIDER"})
                self.trace.log("DecisionAgent", "value_bet",
                               {"outcome": outcome, "ev": ev, "stake": stake}, 0.95,
                               f"EV={ev:.3f}>0, Kelly fractionnaire")

        # Contrôle d'exposition portfolio (risque agrégé)
        total = sum(b["stake"] for b in bets)
        cap = bankroll * self.max_exposure_pct / 100.0
        if total > cap > 0:
            scale = cap / total
            for b in bets:
                b["stake"] = round(b["stake"] * scale, 2)
            total = cap
            self.trace.log("DecisionAgent", "exposure_cap", {"cap": cap}, 0.9,
                           "Exposition agrégée plafonnée")

        return {"value_bets": bets, "bankroll": bankroll,
                "margin": self.logic.bookmaker_margin(odds),
                "total_exposure": round(total, 2)}


# ═══════════════════════════════════════════════════════════════
# CS221 LLM — Prompting adaptatif par architecture de modèle
# ═══════════════════════════════════════════════════════════════

class LLMAgent:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    PROFILES = {
        "openai": {"max_tokens": 900,
                   "system": "Analyste quantitatif sportif. Règles : (1) n'invente aucune donnée ; "
                             "(2) indique DONNÉES INSUFFISANTES si absent ; (3) Markdown structuré ; "
                             "(4) concis, factuel, sans cliché sportif."},
        "anthropic": {"max_tokens": 700,
                      "system": "Analyste quantitatif. Consignes denses : zéro invention de donnée ; "
                                "DONNÉES INSUFFISANTES si absent ; sortie Markdown hiérarchisée ; ton froid."},
        "meta-llama": {"max_tokens": 600,
                       "system": "Tu es un analyste quantitatif sportif. Étape 1 : liste les données fournies. "
                                 "Étape 2 : analyse uniquement ces données. Étape 3 : conclus. "
                                 "Si donnée absente : DONNÉES INSUFFISANTES. Markdown."},
        "qwen": {"max_tokens": 700,
                 "system": "Analyste quantitatif sportif rigoureux. N'utilise que les champs fournis. "
                           "Signale toute donnée manquante par DONNÉES INSUFFISANTES. Markdown structuré."},
        "mistral": {"max_tokens": 600,
                    "system": "Analyste quantitatif. Données fournies uniquement. Markdown. Concis."},
    }
    DEFAULT = PROFILES["openai"]
    GUARD = ("GARDE-FOU NON NÉGOCIABLE : tu ne recommandes jamais une mise que le moteur refuse ; "
             "tu n'inventes aucun chiffre ; tu n'annonces aucune performance.\n\n")

    def __init__(self, api_key, model, trace):
        self.api_key = api_key
        self.model = model
        self.trace = trace

    def _profile(self):
        for prefix, prof in self.PROFILES.items():
            if self.model.startswith(prefix):
                return prof
        return self.DEFAULT

    def generate(self, info, analysis):
        if not self.api_key:
            return "⚠️ Clé OpenRouter absente : synthèse LLM désactivée."
        prof = self._profile()
        user = self._build_user(info, analysis)
        try:
            resp = requests.post(self.BASE_URL,
                                 headers={"Authorization": f"Bearer {self.api_key}",
                                          "Content-Type": "application/json"},
                                 json={"model": self.model,
                                       "messages": [{"role": "system", "content": self.GUARD + prof["system"]},
                                                    {"role": "user", "content": user}],
                                       "temperature": 0.2, "max_tokens": prof["max_tokens"]},
                                 timeout=60)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            self.trace.log("LLMAgent", "synthesis", {"model": self.model}, 1.0,
                           f"Prompt adapté famille {self.model.split('/')[0]}")
            return content
        except Exception as e:
            self.trace.log("LLMAgent", "synthesis_failed", {"error": str(e)[:80]}, 0.0, "Échec appel LLM")
            return f"⚠️ Erreur LLM : {str(e)[:120]}"

    def _build_user(self, info, analysis):
        probs = analysis["model"]["probabilities"]
        src = analysis["model"]["sources"]
        dec = analysis["decision"]
        lines = [f"# {info['home']} vs {info['away']} ({info['league']})",
                 "", "## Probabilités fusionnées (BN)",
                 f"- 1 : {probs['1']}% | N : {probs['N']}% | 2 : {probs['2']}%",
                 "", "## Sources disponibles"]
        for name in ("poisson", "profile", "h2h", "injuries"):
            lines.append(f"- {'✅' if name in src else '❌'} {name}")
        if dec.get("margin") is not None:
            lines += ["", f"## Marge bookmaker : {dec['margin']}%"]
        lines += ["", "## Value bets"]
        if dec["value_bets"]:
            for b in dec["value_bets"]:
                lines.append(f"- {b['outcome']} cote {b['odd']} : EV={b['ev']}, mise={b['stake']}")
        else:
            lines.append("- aucun (EV ≤ 0)")
        lines += ["", "Rédige une analyse qualitative en 3 phrases max, sans répéter les chiffres."]
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# Classification stylistique (heuristiques lisibles)
# ═══════════════════════════════════════════════════════════════

def classify_team_style(profile):
    if not profile:
        return "❓ Données insuffisantes"
    poss = profile.get("possession_avg") or 50
    shots = profile.get("shots_avg") or 10
    sot = profile.get("shots_on_target_avg") or 4
    corners = profile.get("corners_avg") or 5
    fouls = profile.get("fouls_avg") or 12
    ratio = sot / max(shots, 1)
    if poss >= 55 and corners >= 6:
        return "🎯 Dominateur (possession haute, pression constante)"
    if poss <= 45 and ratio >= 0.35:
        return "⚡ Contre-attaque (bloc bas, transitions rapides)"
    if poss >= 55 and ratio < 0.30:
        return "🔄 Stérile (possession sans efficacité)"
    if fouls >= 14:
        return "💪 Physique (jeu haché, fautes nombreuses)"
    return "⚖️ Équilibré"


# ═══════════════════════════════════════════════════════════════
# PARENT AGENT — Orchestration des 4 sous-agents
# ═══════════════════════════════════════════════════════════════

class QuantFootAgent:
    def __init__(self, api_key, openrouter_key="", llm_model="openai/gpt-4o-mini"):
        self.trace = TraceManager()
        self.learning = LearningModule()
        weights = self.learning.load_weights()
        self.data_agent = DataAgent(api_key, self.trace)
        self.model_agent = ModelAgent(self.trace, weights)
        self.decision_agent = DecisionAgent(self.trace)
        self.llm_agent = LLMAgent(openrouter_key, llm_model, self.trace)
        self.trace.log("ParentAgent", "init", {"model": llm_model, "weights": weights}, 1.0,
                       "Sous-agents instanciés, poids BN chargés depuis Learning")

    def analyze_fixture(self, fixture, bankroll=50000.0):
        fx = fixture.get("fixture", {})
        teams = fixture.get("teams", {})
        league = fixture.get("league", {})
        fid, lid, season = fx.get("id"), league.get("id"), league.get("season")
        hid = (teams.get("home") or {}).get("id")
        aid = (teams.get("away") or {}).get("id")

        self.trace.log("ParentAgent", "start", {"fixture_id": fid}, 1.0, "Pipeline lancé")

        data = {
            "bilan_home": self.data_agent.get_team_season_statistics(hid, lid, season) if hid and lid and season else None,
            "bilan_away": self.data_agent.get_team_season_statistics(aid, lid, season) if aid and lid and season else None,
            "profil_home": self.data_agent.get_team_profile(hid) if hid else None,
            "profil_away": self.data_agent.get_team_profile(aid) if aid else None,
            "h2h": self.data_agent.get_head_to_head(hid, aid) if hid and aid else [],
            "injuries": self.data_agent.get_injuries(fid) if fid else [],
        }

        odds = {}
        if fid:
            for entry in self.data_agent.get_odds(fid):
                for bk in (entry.get("bookmakers") or []):
                    for bet in (bk.get("bets") or []):
                        if bet.get("name") == "Match Winner":
                            for v in (bet.get("values") or []):
                                m = {"Home": "1", "Draw": "N", "Away": "2"}
                                if v.get("value") in m:
                                    try:
                                        odds[m[v["value"]]] = float(v["odd"])
                                    except (TypeError, ValueError):
                                        pass
                            if odds:
                                break
                    if odds:
                        break
                if odds:
                    break
        data["odds"] = odds

        diag = {}
        for key in ("bilan_home", "bilan_away", "profil_home", "profil_away", "h2h", "injuries", "odds"):
            v = data.get(key)
            diag[key] = "✅" if v and (not isinstance(v, (list, dict)) or len(v) > 0) else "❌"

        model = self.model_agent.analyze(fixture, data)
        diag["poisson"] = "✅" if model.get("poisson") else "❌"

        decision = self.decision_agent.evaluate(model["probabilities"], odds, bankroll)
        self.learning.record_prediction(fid, model["probabilities"], model["sources"])

        info = {"home": (teams.get("home") or {}).get("name", "?"),
                "away": (teams.get("away") or {}).get("name", "?"),
                "league": league.get("name", "?")}
        llm_text = self.llm_agent.generate(info, {"model": model, "decision": decision})

        self.trace.log("ParentAgent", "done",
                       {"fixture_id": fid, "n_value_bets": len(decision["value_bets"])},
                       1.0, "Pipeline terminé")

        return {"fixture_id": fid,
                "home": info["home"], "away": info["away"],
                "league": info["league"], "season": season,
                "date": fx.get("date", ""),
                "home_logo": (teams.get("home") or {}).get("logo"),
                "away_logo": (teams.get("away") or {}).get("logo"),
                **data, "model": model, "decision": decision,
                "diag": diag, "llm_analysis": llm_text,
                "trace": self.trace.last(25)}

    def save_trace(self):
        return self.trace.save()