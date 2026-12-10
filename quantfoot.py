"""
QuantFoot v13 — Implémentation FIDÈLE CS221.
BN: naive Bayes latent + élimination de variables.
Learning: EM sur CPT avec variable latente + Laplace.
MDP: value iteration. Logic: CNF + résolution + réfutation.
Games: expectimax (utilité log) + maximin. Society: trace + audit équité.
Dépendances: requests uniquement.
"""
import os, json, time, math, hashlib, itertools, requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = BASE_DIR / "cache"; CACHE_DIR.mkdir(exist_ok=True)
LEARN_DIR = BASE_DIR / "learning"; LEARN_DIR.mkdir(exist_ok=True)
LOG_DIR = BASE_DIR / "logs"; LOG_DIR.mkdir(exist_ok=True)

TTL_EMPTY, TTL_NORMAL, TTL_LONG = 60, 3600, 86400
LEARNING_MIN_SAMPLES = 5

# Niveaux de la variable latente Strength (différence de force home-away)
S_LEVELS = [-2, -1, 0, 1, 2]
OUTCOMES = ["1", "N", "2"]


# ═══════════════════════════════════════════════════════════════
# SOCIETY — Traçabilité
# ═══════════════════════════════════════════════════════════════
@dataclass
class TraceLog:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent: str = ""; action: str = ""
    data: Dict = field(default_factory=dict)
    confidence: float = 0.0; reasoning: str = ""
    def to_dict(self):
        return {"timestamp": self.timestamp, "agent": self.agent, "action": self.action,
                "data": self.data, "confidence": self.confidence, "reasoning": self.reasoning}

class TraceManager:
    def __init__(self): self.traces = []
    def log(self, agent, action, data=None, confidence=0.0, reasoning=""):
        self.traces.append(TraceLog(agent, action, data or {}, confidence, reasoning))
        self.traces = self.traces[-500:]
    def last(self, n=25): return [t.to_dict() for t in self.traces[-n:]]
    def save(self, filename=None):
        filename = filename or f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        p = LOG_DIR / filename
        p.write_text(json.dumps([t.to_dict() for t in self.traces], indent=2, ensure_ascii=False), encoding="utf-8")
        return p
    def clear(self): self.traces.clear()


# ═══════════════════════════════════════════════════════════════
# CS221 MDP — Value iteration réelle
# États: (quota_bucket 0..2, cache_fresh 0/1). Actions: cache/fetch/skip
# ═══════════════════════════════════════════════════════════════
class MDPSolver:
    ACTIONS = ["serve_cache", "fetch", "skip"]
    GAMMA = 0.9
    P_FETCH_OK = 0.9

    def __init__(self):
        self.states = [(q, c) for q in (0, 1, 2) for c in (0, 1)]
        self.V = {s: 0.0 for s in self.states}
        self.policy = {}
        self._value_iteration(iterations=60)

    def _reward(self, s, a):
        q, c = s
        if a == "serve_cache":
            return 8.0 if c else 2.0          # frais vs périmé
        if a == "fetch":
            return 10.0 * self.P_FETCH_OK - 1.0 * (1 - self.P_FETCH_OK) - (0.5 if q == 0 else 0.1)
        return -3.0                            # skip = donnée manquante

    def _transition(self, s, a):
        """Retourne [(prob, next_state)]."""
        q, c = s
        if a == "serve_cache":
            return [(1.0, (q, c))]
        if a == "skip":
            return [(1.0, (q, c))]
        # fetch: succès -> cache fresh + quota -1 bucket; échec -> cache stale
        nq = max(0, q - 1) if q > 0 else 0
        return [(self.P_FETCH_OK, (nq, 1)), (1 - self.P_FETCH_OK, (q, 0))]

    def _value_iteration(self, iterations):
        for _ in range(iterations):
            newV = {}
            for s in self.states:
                best, besta = -1e18, self.ACTIONS[0]
                for a in self.ACTIONS:
                    if a == "serve_cache" and s[1] == 0:
                        val = self._reward(s, a) + self.GAMMA * self.V[s]
                    else:
                        val = self._reward(s, a) + self.GAMMA * sum(p * self.V[ns] for p, ns in self._transition(s, a))
                    if val > best: best, besta = val, a
                newV[s] = best
                self.policy[s] = besta
            if max(abs(newV[s] - self.V[s]) for s in self.states) < 1e-6:
                self.V = newV; break
            self.V = newV

    def decide(self, quota_remaining, cache_fresh):
        q = 0 if quota_remaining < 500 else (1 if quota_remaining < 3000 else 2)
        s = (q, 1 if cache_fresh else 0)
        return s, self.policy.get(s, "fetch"), round(self.V.get(s, 0.0), 3)


# ═══════════════════════════════════════════════════════════════
# CS221 LOGIC — Propositionnel CNF + résolution + réfutation
# ═══════════════════════════════════════════════════════════════
class PropLogic:
    """Littéral: ('pos',name)|('neg',name). Clause: tuple de littéraux. KB: liste de clauses."""

    @staticmethod
    def lit(s):
        return ("neg", s[1:]) if s.startswith("~") else ("pos", s)

    @staticmethod
    def negate(l):
        return ("neg", l[1]) if l[0] == "pos" else ("pos", l[1])

    @classmethod
    def clause(cls, *lits):
        return tuple(cls.lit(x) for x in lits)

    @staticmethod
    def resolve(c1, c2):
        for l in c1:
            n = PropLogic.negate(l)
            if n in c2:
                res = tuple(sorted(set(c1) | set(c2) - {l, n}))
                res = tuple(x for x in res if x != l and x != n)
                return res
        return None

    @classmethod
    def entails(cls, kb, query_lits):
        """Preuve par réfutation: KB ∧ ¬query ⊢ ⊥ ?"""
        clauses = list(kb) + [tuple([cls.negate(cls.lit(q))]) for q in query_lits]
        seen = set(clauses)
        frontier = list(clauses)
        for _ in range(400):
            new = []
            for a, b in itertools.combinations(frontier, 2):
                r = cls.resolve(a, b)
                if r is not None:
                    if len(r) == 0:
                        return True, "réfutation: clause vide dérivée"
                    if r not in seen:
                        seen.add(r); new.append(r)
            if not new:
                return False, "saturation: pas de contradiction"
            frontier = new
        return False, "borne atteinte"

    @classmethod
    def is_consistent(cls, kb, facts):
        ok, msg = cls.entails(kb, ["~__dummy__"])
        clauses = list(kb) + [tuple([cls.lit(f)]) for f in facts]
        # contradiction si on dérive la clause vide depuis KB∪faits
        seen = set(clauses); frontier = list(clauses)
        for _ in range(400):
            new = []
            for a, b in itertools.combinations(frontier, 2):
                r = cls.resolve(a, b)
                if r is not None:
                    if len(r) == 0: return False, "KB ∪ faits incohérents"
                    if r not in seen: seen.add(r); new.append(r)
            if not new: return True, "KB ∪ faits cohérents"
            frontier = new
        return True, "borne atteinte (cohérent par défaut)"

DOMAIN_KB = [
    PropLogic.clause("~value_bet", "ev_pos"),
    PropLogic.clause("~ev_pos", "prob_gt_implied"),
    PropLogic.clause("~stake_pos", "value_bet"),
    PropLogic.clause("~bankroll_zero", "~stake_pos"),
    PropLogic.clause("~coherent_probs", "~value_bet"),
]


# ═══════════════════════════════════════════════════════════════
# CS221 BN — Naive Bayes latent + élimination de variables
# ═══════════════════════════════════════════════════════════════
class BayesianNetwork:
    """Variable latente Strength S∈{-2..2}. Capteurs= sources. CPT apprises par EM."""

    def __init__(self, cpts=None):
        c = cpts or {}
        self.prior = c.get("prior", {s: 1.0 / len(S_LEVELS) for s in S_LEVELS})
        self.sensor_cpt = c.get("sensor", {})   # {src: {S: {sig: p}}}
        self.outcome_cpt = c.get("outcome", self._default_outcome_cpt())
        self.reliability = c.get("reliability", {"poisson": .7, "profile": .55, "h2h": .5, "injuries": .6})

    @staticmethod
    def _default_outcome_cpt():
        t = {-2: (.12, .22, .66), -1: (.25, .27, .48), 0: (.35, .30, .35),
             1: (.48, .27, .25), 2: (.66, .22, .12)}
        return {s: dict(zip(OUTCOMES, t[s])) for s in S_LEVELS}

    def _sensor_cpt_for(self, src):
        if src in self.sensor_cpt:
            return self.sensor_cpt[src]
        r = self.reliability.get(src, 0.5)
        cpt = {}
        for s in S_LEVELS:
            target = max(-1, min(1, s))
            d = {target: r}
            others = [x for x in (-1, 0, 1) if x != target]
            for o in others: d[o] = (1 - r) / len(others)
            cpt[s] = d
        return cpt

    def infer(self, signals):
        """Élimination de variables: P(S|e) ∝ P(S)ΠP(sig|S); P(out|e)=Σ_S P(out|S)P(S|e)."""
        post = {}
        for s in S_LEVELS:
            p = self.prior[s]
            for src, sig in signals.items():
                if sig is None: continue
                p *= self._sensor_cpt_for(src)[s].get(sig, 1e-6)
            post[s] = p
        z = sum(post.values()) or 1.0
        post = {s: post[s] / z for s in S_LEVELS}
        out = {o: 0.0 for o in OUTCOMES}
        for s in S_LEVELS:
            for o in OUTCOMES:
                out[o] += self.outcome_cpt[s][o] * post[s]
        return {s: round(post[s], 4) for s in S_LEVELS}, {o: round(out[o] * 100, 2) for o in OUTCOMES}


# ═══════════════════════════════════════════════════════════════
# CS221 LEARNING — EM sur CPT (variable latente) + Laplace
# ═══════════════════════════════════════════════════════════════
class LearningModule:
    LAPLACE = 0.5

    def __init__(self):
        self.pred_file = LEARN_DIR / "predictions.json"
        self.cpt_file = LEARN_DIR / "cpts.json"

    def _load(self):
        if not self.pred_file.exists(): return []
        try: return json.loads(self.pred_file.read_text(encoding="utf-8"))
        except Exception: return []

    def _save(self, p): self.pred_file.write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")

    def record_prediction(self, fixture_id, signals, outcome_probs):
        p = self._load()
        p.append({"fixture_id": fixture_id, "timestamp": datetime.now().isoformat(),
                  "signals": signals, "outcome_probs": outcome_probs, "actual": None})
        self._save(p[-500:])

    def mark_result(self, fixture_id, actual):
        p = self._load()
        for x in p:
            if x["fixture_id"] == fixture_id and x.get("actual") is None:
                x["actual"] = actual; self._save(p); return True
        return False

    def pending(self): return [x for x in self._load() if x.get("actual") is None]
    def count_completed(self): return len([x for x in self._load() if x.get("actual")])

    def fit_em(self, iterations=8):
        """EM: E-step posterior P(S|signals,actual); M-step comptages attendus + Laplace."""
        samples = [x for x in self._load() if x.get("actual")]
        if len(samples) < LEARNING_MIN_SAMPLES:
            return None, len(samples)
        bn = BayesianNetwork(self.load_cpts())
        for _ in range(iterations):
            cnt_prior = {s: self.LAPLACE for s in S_LEVELS}
            cnt_sensor = {src: {s: {g: self.LAPLACE for g in (-1, 0, 1)} for s in S_LEVELS}
                          for src in bn.reliability}
            cnt_out = {s: {o: self.LAPLACE for o in OUTCOMES} for s in S_LEVELS}
            for x in samples:
                sig = x.get("signals", {}); act = x.get("actual")
                # E-step
                post = {}
                for s in S_LEVELS:
                    p = bn.prior[s] * bn.outcome_cpt[s].get(act, 1e-6)
                    for src, g in sig.items():
                        if g is None: continue
                        p *= bn._sensor_cpt_for(src)[s].get(g, 1e-6)
                    post[s] = p
                z = sum(post.values()) or 1.0
                post = {s: post[s] / z for s in S_LEVELS}
                # M-step (comptages attendus)
                for s in S_LEVELS:
                    w = post[s]
                    cnt_prior[s] += w
                    cnt_out[s][act] += w
                    for src, g in sig.items():
                        if g is None or src not in cnt_sensor: continue
                        cnt_sensor[src][s][g] += w
            # Normaliser -> nouvelles CPT
            tot = sum(cnt_prior.values())
            bn.prior = {s: cnt_prior[s] / tot for s in S_LEVELS}
            for src in cnt_sensor:
                bn.sensor_cpt[src] = {s: {g: cnt_sensor[src][s][g] / sum(cnt_sensor[src][s].values())
                                          for g in (-1, 0, 1)} for s in S_LEVELS}
                bn.reliability[src] = round(sum(bn.sensor_cpt[src][s][max(-1, min(1, s))] for s in S_LEVELS) / len(S_LEVELS), 3)
            for s in S_LEVELS:
                tot = sum(cnt_out[s].values())
                bn.outcome_cpt[s] = {o: cnt_out[s][o] / tot for o in OUTCOMES}
        self.save_cpts(bn)
        return bn, len(samples)

    def save_cpts(self, bn):
        self.cpt_file.write_text(json.dumps({"prior": bn.prior, "sensor": bn.sensor_cpt,
                                             "outcome": bn.outcome_cpt, "reliability": bn.reliability},
                                            indent=2), encoding="utf-8")

    def load_cpts(self):
        if self.cpt_file.exists():
            try: return json.loads(self.cpt_file.read_text())
            except Exception: pass
        return {}


# ═══════════════════════════════════════════════════════════════
# CS221 GAMES — Expectimax (utilité log) + maximin
# ═══════════════════════════════════════════════════════════════
class ExpectimaxDecision:
    FRACTIONS = [0.0, 0.25, 0.5, 1.0]

    @staticmethod
    def _util(bankroll_after):
        return math.log(max(bankroll_after, 1.0))

    def evaluate(self, probs, odd, market, bankroll, kelly_full):
        table = []
        for f in self.FRACTIONS:
            stake = round(kelly_full * f, 2)
            eu, worst = 0.0, None
            for o in OUTCOMES:
                p = probs.get(o, 0) / 100.0
                gain = stake * (odd - 1) if o == market else -stake
                after = bankroll + gain
                eu += p * self._util(after)
                worst = after if worst is None else min(worst, after)
            table.append({"fraction": f, "stake": stake,
                          "expectimax": round(eu, 5), "maximin": round(worst, 2)})
        best_eu = max(table, key=lambda r: r["expectimax"])
        best_mm = max(table, key=lambda r: r["maximin"])
        return table, best_eu, best_mm


# ═══════════════════════════════════════════════════════════════
# SOCIETY — Audit d'équité (calibration par groupe)
# ═══════════════════════════════════════════════════════════════
class FairnessAudit:
    THRESHOLD = 0.15

    def audit(self, samples):
        done = [x for x in samples if x.get("actual") and x.get("outcome_probs")]
        fav_ok = fav_n = und_ok = und_n = 0
        for x in done:
            probs = x["outcome_probs"]
            top = max(probs, key=probs.get)
            correct = 1 if top == x["actual"] else 0
            if probs[top] >= 50:
                fav_n += 1; fav_ok += correct
            else:
                und_n += 1; und_ok += correct
        acc_f = fav_ok / fav_n if fav_n else None
        acc_u = und_ok / und_n if und_n else None
        gap = round(abs(acc_f - acc_u), 3) if acc_f is not None and acc_u is not None else None
        alert = gap is not None and gap > self.THRESHOLD and fav_n >= 10 and und_n >= 10
        return {"n_favori": fav_n, "acc_favori": acc_f, "n_outsider": und_n,
                "acc_outsider": acc_u, "gap": gap, "alerte_biais": alert}


# ═══════════════════════════════════════════════════════════════
# DATA AGENT (inchangé v12, piloté par MDPSolver)
# ═══════════════════════════════════════════════════════════════
class DataAgent:
    BASE_URL = "https://v3.football.api-sports.io"

    def __init__(self, api_key, trace, mdp):
        self.api_key = api_key; self.trace = trace; self.mdp = mdp
        self.session = requests.Session()
        self.session.headers.update({"x-apisports-key": api_key})
        self.quota_remaining = 7500; self.quota_total = 7500
        self.last_errors = []

    def _push_error(self, m):
        self.last_errors.append(m[:100]); self.last_errors = self.last_errors[-10:]

    def _cache_key(self, ep, pr): return hashlib.md5(f"{ep}:{json.dumps(pr, sort_keys=True)}".encode()).hexdigest()

    def _load_cache(self, k):
        cf, mf = CACHE_DIR / f"{k}.json", CACHE_DIR / f"{k}.meta"
        if not cf.exists() or not mf.exists(): return None
        try:
            meta = json.loads(mf.read_text())
            if time.time() - meta.get("timestamp", 0) > meta.get("ttl", 0): return None
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception: return None

    def _save_cache(self, k, d, ttl):
        try:
            (CACHE_DIR / f"{k}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            (CACHE_DIR / f"{k}.meta").write_text(json.dumps({"timestamp": time.time(), "ttl": ttl}))
        except Exception as e: self._push_error(f"cache_save: {e}")

    def purge_cache(self):
        n = 0
        for f in list(CACHE_DIR.glob("*.json")) + list(CACHE_DIR.glob("*.meta")):
            try: f.unlink(); n += 1
            except Exception: pass
        return n

    def status(self):
        d, st = self._request("status", {}, ttl=300)
        if not d or st.startswith("error"): return False, {"error": st}
        r = d.get("response", {}) or {}
        sub, req = r.get("subscription", {}) or {}, r.get("requests", {}) or {}
        return True, {"plan": sub.get("plan"), "active": sub.get("active"),
                      "used": req.get("current"), "limit_day": req.get("limit_day")}

    def _request(self, endpoint, params=None, ttl=TTL_NORMAL):
        params = params or {}
        key = self._cache_key(endpoint, params)
        cached = self._load_cache(key)
        state, action, val = self.mdp.decide(self.quota_remaining, cached is not None)
        self.trace.log("DataAgent", f"mdp:{endpoint}", {"state": state, "action": action, "V": val},
                       1.0, f"π*(s)={action} (value iteration)")
        if action == "serve_cache" and cached is not None:
            return cached, "cache"
        if action == "skip" and cached is None:
            return None, "error:skip"
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(f"{self.BASE_URL}/{endpoint}", params=params, timeout=15)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt); continue
                break
            except Exception as e:
                if attempt == 2:
                    self._push_error(f"{endpoint}: {e}"); return None, f"error:{e}"
                time.sleep(2 ** attempt)
        try:
            if "x-ratelimit-requests-remaining" in resp.headers:
                self.quota_remaining = int(resp.headers["x-ratelimit-requests-remaining"])
            if "x-ratelimit-requests-limit" in resp.headers:
                self.quota_total = int(resp.headers["x-ratelimit-requests-limit"])
            if resp.status_code >= 400:
                self._push_error(f"{endpoint}: HTTP {resp.status_code}"); return None, f"error:HTTP{resp.status_code}"
            data = resp.json()
            if data.get("errors"):
                self._push_error(f"{endpoint}: {str(data['errors'])[:60]}"); return None, "error:api"
            response = data.get("response")
            empty = response is None or (isinstance(response, (list, dict)) and len(response) == 0)
            self._save_cache(key, data, TTL_EMPTY if empty else ttl)
            return data, "empty" if empty else "success"
        except Exception as e:
            self._push_error(f"{endpoint}: {e}"); return None, f"error:{e}"

    def get_fixtures(self, **p):
        d, _ = self._request("fixtures", p); return (d or {}).get("response", []) or []

    def get_fixture_statistics(self, fid):
        d, st = self._request("fixtures/statistics", {"fixture": fid})
        if not d or st == "empty": return {}
        out = {}
        for ts in d.get("response", []) or []:
            tid = (ts.get("team") or {}).get("id")
            if not tid: continue
            s = {}
            for x in ts.get("statistics", []) or []:
                n, v = x.get("type"), x.get("value")
                if n and v is not None:
                    if isinstance(v, str) and "%" in v:
                        try: v = float(v.replace("%", ""))
                        except ValueError: pass
                    s[n] = v
            out[tid] = s
        return out

    def get_team_season_statistics(self, tid, lid, season):
        for s in (season, season - 1, season + 1):
            d, st = self._request("teams/statistics", {"team": tid, "league": lid, "season": s}, ttl=TTL_LONG)
            if not d or st == "empty": continue
            r = d.get("response")
            if not isinstance(r, dict): continue
            fx = r.get("fixtures", {}) or {}
            if (fx.get("played") or {}).get("total", 0) < 1: continue
            g = r.get("goals", {}) or {}
            return {"matches_played": fx["played"]["total"],
                    "wins": (fx.get("wins") or {}).get("total", 0),
                    "draws": (fx.get("draws") or {}).get("total", 0),
                    "losses": (fx.get("loses") or {}).get("total", 0),
                    "goals_for_avg": float((g.get("for") or {}).get("average", {}).get("total", 0) or 0),
                    "goals_against_avg": float((g.get("against") or {}).get("average", {}).get("total", 0) or 0),
                    "form": r.get("form", ""),
                    "clean_sheets": (fx.get("clean_sheet") or {}).get("total", 0),
                    "failed_to_score": (fx.get("failed_to_score") or {}).get("total", 0),
                    "season_used": s}
        return None

    def get_head_to_head(self, t1, t2, last=5):
        d, st = self._request("fixtures/headtohead", {"h2h": f"{t1}-{t2}", "last": last})
        return ((d or {}).get("response", []) or []), st

    def get_injuries(self, fid):
        d, _ = self._request("injuries", {"fixture": fid}); return (d or {}).get("response", []) or []

    def get_odds(self, fid):
        d, _ = self._request("odds", {"fixture": fid}); return (d or {}).get("response", []) or []

    def get_team_profile(self, tid, n_matches=3, league_id=None):
        p = {"team": tid, "status": "FT", "last": n_matches * 3}
        if league_id: p["league"] = league_id
        fx = self.get_fixtures(**p)
        fin = [f for f in fx if (f.get("fixture", {}).get("status", {}).get("short") == "FT")][:n_matches * 2]
        if not fin: return None
        stats_list = []
        for f in fin:
            fid = (f.get("fixture") or {}).get("id")
            if not fid: continue
            ts = self.get_fixture_statistics(fid).get(tid)
            if not ts: continue
            poss, shots = ts.get("Ball Possession"), ts.get("Total Shots")
            if poss is None or not any(isinstance(ts.get(k), (int, float)) for k in ("Total Shots", "Corner Kicks", "Fouls")):
                continue
            stats_list.append(ts)
            if len(stats_list) >= n_matches: break
        if len(stats_list) < 2: return None
        def avg(k):
            v = [s.get(k) for s in stats_list if isinstance(s.get(k), (int, float))]
            return round(sum(v) / len(v), 1) if v else None
        return {"possession_avg": avg("Ball Possession"), "shots_avg": avg("Total Shots"),
                "shots_on_target_avg": avg("Shots on Goal"), "corners_avg": avg("Corner Kicks"),
                "fouls_avg": avg("Fouls"), "yellow_cards_avg": avg("Yellow Cards"),
                "n_matches_analyzed": len(stats_list)}


# ═══════════════════════════════════════════════════════════════
# POISSON (capteur du BN)
# ═══════════════════════════════════════════════════════════════
def poisson_pmf(k, lam):
    if lam <= 0: return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)

def poisson_predict(ha, ad, aa, hd, home_adv=1.15, max_goals=7):
    lh, la = max(0.1, ha * ad * home_adv), max(0.1, aa * hd)
    p1 = pn = p2 = pu = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson_pmf(i, lh) * poisson_pmf(j, la)
            if i > j: p1 += p
            elif i == j: pn += p
            else: p2 += p
            if i + j < 2.5: pu += p
    return {"1": round(p1 * 100, 2), "N": round(pn * 100, 2), "2": round(p2 * 100, 2),
            "over25": round((1 - pu) * 100, 2), "lambda_home": round(lh, 2), "lambda_away": round(la, 2)}


def discret_signal(d, thresh):
    return 1 if d > thresh else (-1 if d < -thresh else 0)


# ═══════════════════════════════════════════════════════════════
# LLM AGENT (inchangé v12)
# ═══════════════════════════════════════════════════════════════
class LLMAgent:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    KEY_URL = "https://openrouter.ai/api/v1/key"
    PROFILES = {
        "openai": {"max_tokens": 900, "system": "Analyste quantitatif sportif. (1) n'invente aucune donnée; (2) DONNÉES INSUFFISANTES si absent; (3) Markdown; (4) concis, factuel."},
        "anthropic": {"max_tokens": 700, "system": "Analyste quantitatif. Consignes denses: zéro invention; DONNÉES INSUFFISANTES si absent; Markdown hiérarchisé; ton froid."},
        "meta-llama": {"max_tokens": 600, "system": "Analyste quantitatif. Étape1 liste données; Étape2 analyse ces données; Étape3 conclus. Absent=DONNÉES INSUFFISANTES. Markdown."},
        "qwen": {"max_tokens": 700, "system": "Analyste quantitatif rigoureux. Champs fournis uniquement. Manquant=DONNÉES INSUFFISANTES. Markdown structuré."},
        "mistral": {"max_tokens": 600, "system": "Analyste quantitatif. Données fournies uniquement. Markdown. Concis."},
    }
    DEFAULT = PROFILES["openai"]
    GUARD = ("GARDE-FOU NON NÉGOCIABLE: ne recommande jamais une mise que le moteur refuse; "
             "n'invente aucun chiffre; n'annonce aucune performance.\n\n")

    def __init__(self, key, model, trace):
        self.api_key = key; self.model = model; self.trace = trace

    def _profile(self):
        for p, prof in self.PROFILES.items():
            if self.model.startswith(p): return prof
        return self.DEFAULT

    def verify_key(self):
        if not self.api_key: return False, "Aucune clé OpenRouter."
        try:
            r = requests.get(self.KEY_URL, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=15)
            if r.status_code == 401:
                return False, "Clé REJETÉE (401): whitespace invisible, clé révoquée/compromise, ou régénérée. Régénérez-la."
            if r.status_code == 403:
                return False, "Clé interdite (403): restrictions IP/domaine."
            r.raise_for_status()
            d = r.json().get("data") or {}
            return True, f"✅ Clé valide · label='{d.get('label')}' · usage=${float(d.get('usage', 0)):.4f} · limite={d.get('limit') or 'illimité'}"
        except Exception as e:
            return False, f"Erreur test: {str(e)[:80]}"

    def generate(self, info, analysis):
        if not self.api_key: return "⚠️ Clé OpenRouter absente: synthèse désactivée."
        prof = self._profile()
        user = self._build_user(info, analysis)
        try:
            r = requests.post(self.BASE_URL,
                              headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                              json={"model": self.model,
                                    "messages": [{"role": "system", "content": self.GUARD + prof["system"]},
                                                {"role": "user", "content": user}],
                                    "temperature": 0.2, "max_tokens": prof["max_tokens"]}, timeout=60)
            if r.status_code == 401:
                return "⚠️ Clé OpenRouter rejetée (401). Cliquez '🔑 Tester clé OpenRouter' puis régénérez-la."
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"⚠️ Erreur LLM: {str(e)[:120]}"

    def _build_user(self, info, an):
        bn = an["bn"]; dec = an["decision"]
        lines = [f"# {info['home']} vs {info['away']} ({info['league']})",
                 "", "## Posterior BN sur Strength (latent)",
                 f"- {bn['posterior']}",
                 f"- Probas outcome: {bn['outcome']}",
                 f"- Signaux capteurs: {bn['signals']}",
                 "", "## Decision expectimax",
                 f"- marché={dec.get('market')} cote={dec.get('odd')} stake={dec.get('chosen', {}).get('stake')}",
                 "", "Rédige 3 phrases max d'analyse qualitative, sans répéter les chiffres, en signalant toute incertitude."]
        return "\n".join(lines)


def classify_team_style(profile):
    if not profile: return "❓ Données insuffisantes"
    poss = profile.get("possession_avg") or 50
    shots = profile.get("shots_avg") or 10
    sot = profile.get("shots_on_target_avg") or 4
    corners = profile.get("corners_avg") or 5
    fouls = profile.get("fouls_avg") or 12
    ratio = sot / max(shots, 1)
    if poss >= 55 and corners >= 6: return "🎯 Dominateur"
    if poss <= 45 and ratio >= 0.35: return "⚡ Contre-attaque"
    if poss >= 55 and ratio < 0.30: return "🔄 Stérile"
    if fouls >= 14: return "💪 Physique"
    return "⚖️ Équilibré"


# ═══════════════════════════════════════════════════════════════
# PARENT AGENT v13
# ═══════════════════════════════════════════════════════════════
class QuantFootAgent:
    def __init__(self, api_key, openrouter_key="", llm_model="openai/gpt-4o-mini"):
        self.trace = TraceManager()
        self.mdp = MDPSolver()
        self.learning = LearningModule()
        self.fairness = FairnessAudit()
        self.data_agent = DataAgent(api_key, self.trace, self.mdp)
        self.llm_agent = LLMAgent(openrouter_key, llm_model, self.trace)
        self.bn = BayesianNetwork(self.learning.load_cpts())
        self.expectimax = ExpectimaxDecision()
        self.trace.log("ParentAgent", "init",
                       {"policy": self.mdp.policy, "cpts_apprises": bool(self.learning.load_cpts())},
                       1.0, "MDP résolu par value iteration; BN chargé avec CPT EM si dispo")

    def _signals(self, data):
        sig = {}
        bh, ba = data.get("bilan_home"), data.get("bilan_away")
        if bh and ba:
            p = poisson_predict(max(bh["goals_for_avg"], .3), max(ba["goals_against_avg"], .3),
                                max(ba["goals_for_avg"], .3), max(bh["goals_against_avg"], .3))
            data["poisson"] = p
            sig["poisson"] = discret_signal(p["1"] - p["2"], 8)
        ph, pa = data.get("profil_home"), data.get("profil_away")
        if ph and pa and ph.get("possession_avg") is not None:
            d = (ph["possession_avg"] - pa["possession_avg"]) / 100.0
            eff_h = (ph.get("shots_on_target_avg") or 0) / max(ph.get("shots_avg") or 1, 1)
            eff_a = (pa.get("shots_on_target_avg") or 0) / max(pa.get("shots_avg") or 1, 1)
            sig["profile"] = discret_signal(d + 0.25 * (eff_h - eff_a), 0.05)
        h2h = data.get("h2h") or []
        if h2h:
            wh = wa = 0
            for m in h2h:
                g = m.get("goals") or {}
                hg, ag = g.get("home") or 0, g.get("away") or 0
                if hg > ag: wh += 1
                elif ag > hg: wa += 1
            sig["h2h"] = discret_signal(wh - wa, 1)
        inj = data.get("injuries") or []
        if inj:
            hid = data.get("_hid"); aid = data.get("_aid")
            nh = sum(1 for i in inj if (i.get("team") or {}).get("id") == hid)
            na = sum(1 for i in inj if (i.get("team") or {}).get("id") == aid)
            sig["injuries"] = discret_signal(na - nh, 1)
        return sig

    def analyze_fixture(self, fixture, bankroll=50000.0):
        fx = fixture.get("fixture", {}); teams = fixture.get("teams", {}); league = fixture.get("league", {})
        fid, lid, season = fx.get("id"), league.get("id"), league.get("season")
        hid = (teams.get("home") or {}).get("id"); aid = (teams.get("away") or {}).get("id")
        self.trace.log("ParentAgent", "start", {"fixture_id": fid}, 1.0, "Pipeline v13")

        data = {"_hid": hid, "_aid": aid,
                "bilan_home": self.data_agent.get_team_season_statistics(hid, lid, season) if hid and lid and season else None,
                "bilan_away": self.data_agent.get_team_season_statistics(aid, lid, season) if aid and lid and season else None,
                "profil_home": self.data_agent.get_team_profile(hid, league_id=lid) if hid else None,
                "profil_away": self.data_agent.get_team_profile(aid, league_id=lid) if aid else None,
                "injuries": self.data_agent.get_injuries(fid) if fid else []}
        h2h_list, h2h_status = self.data_agent.get_head_to_head(hid, aid) if hid and aid else ([], "skip")
        data["h2h"] = h2h_list

        odds = {}
        if fid:
            for entry in self.data_agent.get_odds(fid):
                for bk in (entry.get("bookmakers") or []):
                    for bet in (bk.get("bets") or []):
                        if bet.get("name") == "Match Winner":
                            for v in (bet.get("values") or []):
                                m = {"Home": "1", "Draw": "N", "Away": "2"}
                                if v.get("value") in m:
                                    try: odds[m[v["value"]]] = float(v["odd"])
                                    except (TypeError, ValueError): pass
                            if odds: break
                    if odds: break
                if odds: break
        data["odds"] = odds

        # BN: signaux -> inférence exacte
        signals = self._signals(data)
        posterior, outcome = self.bn.infer(signals)
        self.trace.log("ModelAgent(BN)", "inference",
                       {"posterior": posterior, "outcome": outcome}, 0.9,
                       "Élimination de variables sur Strength latent")

        # Logic: cohérence + preuve
        facts = []
        margin = None
        if odds and all(k in odds for k in OUTCOMES):
            margin = round((sum(1 / odds[k] for k in OUTCOMES) - 1) * 100, 2)
        best_market, best_odd, best_ev, kelly_full = None, None, 0.0, 0.0
        for o in OUTCOMES:
            if o in odds:
                ev = (outcome[o] / 100.0) * odds[o] - 1
                if ev > best_ev:
                    best_ev, best_market, best_odd = ev, o, odds[o]
        if best_market:
            b = best_odd - 1; p = outcome[best_market] / 100.0
            kelly_full = round(max(0.0, (b * p - (1 - p)) / b) * bankroll, 2)
            facts += ["ev_pos" if best_ev > 0 else "~ev_pos",
                      "prob_gt_implied" if p > 1 / best_odd else "~prob_gt_implied",
                      "value_bet" if best_ev > 0 else "~value_bet",
                      "stake_pos" if kelly_full > 0 else "~stake_pos",
                      "coherent_probs"]
        consistent, cons_msg = PropLogic.is_consistent(DOMAIN_KB, facts)
        proof_msg = None
        if "stake_pos" in facts:
            ok, proof_msg = PropLogic.entails(DOMAIN_KB + [tuple([PropLogic.lit(f)]) for f in facts],
                                              ["prob_gt_implied"])
        self.trace.log("LogicAgent", "resolution", {"consistent": consistent, "proof": proof_msg},
                       1.0 if consistent else 0.0, cons_msg)

        # Games: expectimax + maximin
        decision = {"market": best_market, "odd": best_odd, "kelly_full": kelly_full,
                    "margin": margin, "expectimax": [], "chosen": None, "maximin": None,
                    "value_bets": [], "total_exposure": 0.0}
        if best_market and best_ev > 0:
            table, best_eu, best_mm = self.expectimax.evaluate(outcome, best_odd, best_market, bankroll, kelly_full)
            decision["expectimax"] = table
            decision["chosen"] = best_eu
            decision["maximin"] = best_mm
            decision["value_bets"] = [{
                "outcome": best_market, "model_prob": outcome[best_market],
                "implied_prob": round(100 / best_odd, 2), "odd": best_odd,
                "edge": round(outcome[best_market] - 100 / best_odd, 2),
                "ev": round(best_ev, 4), "stake": best_eu["stake"],
                "recommendation": "💰 BET" if best_ev > 0.05 else "🤔 CONSIDER"}]
            decision["total_exposure"] = best_eu["stake"]
        self.trace.log("DecisionAgent(Games)", "expectimax",
                       {"chosen": decision["chosen"], "maximin": decision["maximin"]}, 0.95,
                       "Expectimax utilité log vs maximin pire-cas")

        self.learning.record_prediction(fid, signals, outcome)
        fair = self.fairness.audit(self.learning._load())

        diag = {}
        for key in ("bilan_home", "bilan_away", "profil_home", "profil_away", "injuries", "odds"):
            v = data.get(key)
            diag[key] = "✅" if v and (not isinstance(v, (list, dict)) or len(v) > 0) else "❌"
        diag["h2h"] = "✅" if h2h_list else ("❌" if str(h2h_status).startswith("error") else "➖")
        diag["poisson"] = "✅" if data.get("poisson") else "❌"

        info = {"home": (teams.get("home") or {}).get("name", "?"),
                "away": (teams.get("away") or {}).get("name", "?"),
                "league": league.get("name", "?")}
        llm_text = self.llm_agent.generate(info, {"bn": {"posterior": posterior, "outcome": outcome,
                                                         "signals": signals}, "decision": decision})

        return {"fixture_id": fid, "home": info["home"], "away": info["away"],
                "league": info["league"], "season": season, "date": fx.get("date", ""),
                "home_logo": (teams.get("home") or {}).get("logo"),
                "away_logo": (teams.get("away") or {}).get("logo"),
                **{k: v for k, v in data.items() if not k.startswith("_")},
                "h2h_status": h2h_status,
                "bn": {"posterior": posterior, "outcome": outcome, "signals": signals,
                       "reliabilities": self.bn.reliability},
                "logic": {"consistent": consistent, "msg": cons_msg, "proof": proof_msg},
                "decision": decision, "fairness": fair,
                "learning": {"n_completed": self.learning.count_completed(),
                             "n_pending": len(self.learning.pending()),
                             "threshold": LEARNING_MIN_SAMPLES},
                "diag": diag, "llm_analysis": llm_text, "trace": self.trace.last(25)}

    def save_trace(self): return self.trace.save()