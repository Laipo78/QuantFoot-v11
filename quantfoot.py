"""
QuantFoot v14 — CS221, bugs corrigés.

CORRECTIONS vs v13 :
 1. TraceLog : arguments NOMMÉS (les positionnels décalaient tous les champs)
 2. Fairness : garde sur None avant formatage
 3. Poisson : λ = ha·ad/μ (forme Maher) au lieu de ha·ad (inflation ~55%)
 4. MDP : coût du fetch croissant avec la rareté du quota → politique non dégénérée
 5. S ∈ {-1,0,1} : aligné sur la sortie des capteurs (identifiabilité)
 6. EM : seuil 60, comptage des paramètres, avertissement in-sample
 7. Kelly : fraction plafonnée
 8. Résolution : tous les résolvants, tautologies écartées

AUCUNE performance n'est annoncée. Les constantes de récompense et μ sont
des CHOIX de modélisation déclarés, non des valeurs estimées.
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
LEARNING_MIN_SAMPLES = 60

# CHOIX de modélisation, à calibrer sur les moyennes réelles de la ligue.
MU_LIGUE = 1.35
HOME_ADV = 1.12

# 3 niveaux = plage de sortie des capteurs → identifiable.
S_LEVELS = [-1, 0, 1]
OUTCOMES = ["1", "N", "2"]
SIGNAL_VALUES = [-1, 0, 1]
SENSOR_NAMES = ["poisson", "profile", "h2h", "injuries"]


# ═══════════════════════════════════════ SOCIETY — trace

@dataclass
class TraceLog:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent: str = ""
    action: str = ""
    data: Dict = field(default_factory=dict)
    confidence: float = 0.0
    reasoning: str = ""

    def to_dict(self):
        return {"timestamp": self.timestamp, "agent": self.agent, "action": self.action,
                "data": self.data, "confidence": float(self.confidence),
                "reasoning": self.reasoning}


class TraceManager:
    def __init__(self): self.traces: List[TraceLog] = []

    def log(self, agent, action, data=None, confidence=0.0, reasoning=""):
        # CORRECTION 1 : arguments nommés, jamais positionnels.
        self.traces.append(TraceLog(agent=agent, action=action, data=data or {},
                                    confidence=float(confidence), reasoning=reasoning))
        self.traces = self.traces[-500:]

    def last(self, n=25): return [t.to_dict() for t in self.traces[-n:]]

    def save(self, filename=None):
        filename = filename or f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        p = LOG_DIR / filename
        p.write_text(json.dumps([t.to_dict() for t in self.traces], indent=2, ensure_ascii=False),
                     encoding="utf-8")
        return p

    def clear(self): self.traces.clear()


# ═══════════════════════════════════════ MDP — value iteration

class MDPSolver:
    """
    États : (bucket_quota 0..2, cache_frais 0/1). Actions : cache / fetch / skip.
    CORRECTION 4 : le coût du fetch croît quand le quota se raréfie, et la
    récompense du cache frais dépasse celle du fetch. Sans cela π* = fetch
    partout et le cache n'est jamais utilisé.
    Récompenses = CHOIX de conception, non mesurées.
    """
    ACTIONS = ["serve_cache", "fetch", "skip"]
    GAMMA = 0.9
    P_FETCH_OK = 0.9
    R_CACHE_FRESH = 9.5
    R_CACHE_STALE = 2.0
    R_SKIP = -3.0
    COUT_FETCH = {0: 12.0, 1: 4.0, 2: 0.5}

    def __init__(self):
        self.states = [(q, c) for q in (0, 1, 2) for c in (0, 1)]
        self.V = {s: 0.0 for s in self.states}
        self.policy = {s: "fetch" for s in self.states}
        self.iterations_faites = 0
        self._value_iteration(max_iter=200, tol=1e-8)

    def _reward(self, s, a):
        q, c = s
        if a == "serve_cache":
            return self.R_CACHE_FRESH if c else self.R_CACHE_STALE
        if a == "fetch":
            return 10.0 * self.P_FETCH_OK - 1.0 * (1 - self.P_FETCH_OK) - self.COUT_FETCH[q]
        return self.R_SKIP

    def _transition(self, s, a):
        q, c = s
        if a in ("serve_cache", "skip"):
            return [(1.0, (q, c))]
        nq = max(0, q - 1)
        return [(self.P_FETCH_OK, (nq, 1)), (1 - self.P_FETCH_OK, (q, 0))]

    def _value_iteration(self, max_iter, tol):
        for k in range(max_iter):
            newV, newPolicy = {}, {}
            for s in self.states:
                best, besta = -1e18, self.ACTIONS[0]
                for a in self.ACTIONS:
                    val = self._reward(s, a) + self.GAMMA * sum(
                        p * self.V[ns] for p, ns in self._transition(s, a))
                    if val > best:
                        best, besta = val, a
                newV[s], newPolicy[s] = best, besta
            delta = max(abs(newV[s] - self.V[s]) for s in self.states)
            self.V, self.policy = newV, newPolicy
            self.iterations_faites = k + 1
            if delta < tol:
                break

    def decide(self, quota_remaining, cache_fresh):
        q = 0 if quota_remaining < 500 else (1 if quota_remaining < 3000 else 2)
        s = (q, 1 if cache_fresh else 0)
        return s, self.policy.get(s, "fetch"), round(self.V.get(s, 0.0), 3)

    def table(self):
        return [{"etat": f"quota={s[0]}, cache={'frais' if s[1] else 'périmé'}",
                 "action": self.policy[s], "V": round(self.V[s], 3)} for s in self.states]


# ═══════════════════════════════════════ LOGIC — résolution

class PropLogic:
    @staticmethod
    def lit(s): return ("neg", s[1:]) if s.startswith("~") else ("pos", s)

    @staticmethod
    def negate(l): return ("neg", l[1]) if l[0] == "pos" else ("pos", l[1])

    @classmethod
    def clause(cls, *lits): return tuple(sorted(set(cls.lit(x) for x in lits)))

    @staticmethod
    def _tautology(c):
        s = set(c)
        return any(PropLogic.negate(l) in s for l in c)

    @classmethod
    def resolve_all(cls, c1, c2):
        """CORRECTION 8 : tous les résolvants, tautologies écartées."""
        out = []
        for l in c1:
            n = cls.negate(l)
            if n in c2:
                res = tuple(sorted((set(c1) - {l}) | (set(c2) - {n})))
                if not cls._tautology(res):
                    out.append(res)
        return out

    @classmethod
    def _saturate(cls, clauses, borne=600):
        seen = set(clauses)
        frontier = list(clauses)
        for _ in range(borne):
            new = []
            pool = list(seen)
            for a, b in itertools.combinations(pool, 2):
                for r in cls.resolve_all(a, b):
                    if len(r) == 0:
                        return True, "réfutation : clause vide dérivée", seen
                    if r not in seen:
                        seen.add(r); new.append(r)
            if not new:
                return False, "saturation : pas de contradiction", seen
            frontier = new
        return False, "borne atteinte", seen

    @classmethod
    def entails(cls, kb, query_lits):
        clauses = list(kb) + [tuple([cls.negate(cls.lit(q))]) for q in query_lits]
        ok, msg, _ = cls._saturate(clauses)
        return ok, msg

    @classmethod
    def is_consistent(cls, kb, facts):
        clauses = list(kb) + [tuple([cls.lit(f)]) for f in facts]
        ok, msg, _ = cls._saturate(clauses)
        return (not ok), ("KB ∪ faits cohérents" if not ok else "KB ∪ faits incohérents")


DOMAIN_KB = [
    PropLogic.clause("~value_bet", "ev_pos"),
    PropLogic.clause("~ev_pos", "prob_gt_implied"),
    PropLogic.clause("~stake_pos", "value_bet"),
    PropLogic.clause("~bankroll_zero", "~stake_pos"),
    PropLogic.clause("~coherent_probs", "~value_bet"),
]


# ═══════════════════════════════════════ BN — naïve Bayes latent

class BayesianNetwork:
    """
    S latent ∈ {-1,0,1}. Capteurs → S → issue.
    CORRECTION 5 : 3 niveaux alignés sur la sortie des capteurs.
    Inférence exacte par élimination de variables (S est la seule variable cachée).
    """

    def __init__(self, cpts=None):
        c = cpts or {}
        self.prior = {int(k): v for k, v in (c.get("prior") or {}).items()} or \
                     {s: 1.0 / len(S_LEVELS) for s in S_LEVELS}
        self.sensor_cpt = {}
        for src, tab in (c.get("sensor") or {}).items():
            self.sensor_cpt[src] = {int(s): {int(g): p for g, p in row.items()}
                                    for s, row in tab.items()}
        self.outcome_cpt = {}
        for s, row in (c.get("outcome") or {}).items():
            self.outcome_cpt[int(s)] = dict(row)
        if not self.outcome_cpt:
            self.outcome_cpt = self._default_outcome_cpt()
        self.reliability = c.get("reliability") or \
                           {"poisson": .70, "profile": .55, "h2h": .50, "injuries": .60}

    @staticmethod
    def _default_outcome_cpt():
        t = {-1: (.24, .28, .48), 0: (.36, .30, .34), 1: (.48, .28, .24)}
        return {s: dict(zip(OUTCOMES, t[s])) for s in S_LEVELS}

    def _sensor_cpt_for(self, src):
        if src in self.sensor_cpt:
            return self.sensor_cpt[src]
        r = self.reliability.get(src, 0.5)
        cpt = {}
        for s in S_LEVELS:
            d = {s: r}
            others = [x for x in SIGNAL_VALUES if x != s]
            for o in others:
                d[o] = (1 - r) / len(others)
            cpt[s] = d
        return cpt

    def n_parameters(self):
        return len(S_LEVELS) + len(S_LEVELS) * len(OUTCOMES) + \
               len(SENSOR_NAMES) * len(S_LEVELS) * len(SIGNAL_VALUES)

    def infer(self, signals):
        post = {}
        for s in S_LEVELS:
            p = self.prior.get(s, 1.0 / len(S_LEVELS))
            for src, sig in signals.items():
                if sig is None: continue
                p *= self._sensor_cpt_for(src).get(s, {}).get(sig, 1e-6)
            post[s] = p
        z = sum(post.values()) or 1.0
        post = {s: post[s] / z for s in S_LEVELS}
        out = {o: 0.0 for o in OUTCOMES}
        for s in S_LEVELS:
            for o in OUTCOMES:
                out[o] += self.outcome_cpt.get(s, {}).get(o, 0.0) * post[s]
        z2 = sum(out.values()) or 1.0
        return ({s: round(post[s], 4) for s in S_LEVELS},
                {o: round(100 * out[o] / z2, 2) for o in OUTCOMES})


# ═══════════════════════════════════════ LEARNING — EM

class LearningModule:
    LAPLACE = 0.5

    def __init__(self):
        self.pred_file = LEARN_DIR / "predictions.json"
        self.cpt_file = LEARN_DIR / "cpts.json"

    def _load(self):
        if not self.pred_file.exists(): return []
        try: return json.loads(self.pred_file.read_text(encoding="utf-8"))
        except Exception: return []

    def _save(self, p):
        self.pred_file.write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")

    def record_prediction(self, fixture_id, signals, outcome_probs):
        if fixture_id is None: return
        p = self._load()
        if any(x.get("fixture_id") == fixture_id for x in p): return
        p.append({"fixture_id": fixture_id, "timestamp": datetime.now().isoformat(),
                  "signals": signals, "outcome_probs": outcome_probs, "actual": None})
        self._save(p[-2000:])

    def mark_result(self, fixture_id, actual):
        p = self._load()
        for x in p:
            if x["fixture_id"] == fixture_id and x.get("actual") is None:
                x["actual"] = actual; self._save(p); return True
        return False

    def pending(self): return [x for x in self._load() if x.get("actual") is None]
    def completed(self): return [x for x in self._load() if x.get("actual")]
    def count_completed(self): return len(self.completed())

    def ratio_parametres(self):
        n = self.count_completed()
        p = BayesianNetwork().n_parameters()
        return {"n_echantillons": n, "n_parametres": p,
                "ratio": round(p / n, 2) if n else None,
                "suffisant": n >= LEARNING_MIN_SAMPLES}

    def fit_em(self, iterations=25, tol=1e-6):
        """
        EM sur CPT avec S latent. E-step : P(S | signaux, issue).
        M-step : comptages attendus + Laplace.
        CORRECTION 6 : seuil 60, suivi de la log-vraisemblance, avertissement in-sample.
        """
        samples = self.completed()
        if len(samples) < LEARNING_MIN_SAMPLES:
            return None, len(samples), {"motif": f"seuil {LEARNING_MIN_SAMPLES} non atteint"}
        bn = BayesianNetwork(self.load_cpts())
        prev_ll, historique = None, []
        for it in range(iterations):
            cnt_prior = {s: self.LAPLACE for s in S_LEVELS}
            cnt_sensor = {src: {s: {g: self.LAPLACE for g in SIGNAL_VALUES} for s in S_LEVELS}
                          for src in SENSOR_NAMES}
            cnt_out = {s: {o: self.LAPLACE for o in OUTCOMES} for s in S_LEVELS}
            ll = 0.0
            for x in samples:
                sig, act = x.get("signals", {}), x.get("actual")
                post = {}
                for s in S_LEVELS:
                    p = bn.prior.get(s, 1e-9) * bn.outcome_cpt.get(s, {}).get(act, 1e-9)
                    for src, g in sig.items():
                        if g is None: continue
                        p *= bn._sensor_cpt_for(src).get(s, {}).get(g, 1e-9)
                    post[s] = p
                z = sum(post.values()) or 1.0
                ll += math.log(z)
                post = {s: post[s] / z for s in S_LEVELS}
                for s in S_LEVELS:
                    w = post[s]
                    cnt_prior[s] += w
                    cnt_out[s][act] += w
                    for src, g in sig.items():
                        if g is None or src not in cnt_sensor: continue
                        if g not in cnt_sensor[src][s]: continue
                        cnt_sensor[src][s][g] += w
            tot = sum(cnt_prior.values())
            bn.prior = {s: cnt_prior[s] / tot for s in S_LEVELS}
            bn.sensor_cpt = {}
            for src in cnt_sensor:
                bn.sensor_cpt[src] = {
                    s: {g: cnt_sensor[src][s][g] / sum(cnt_sensor[src][s].values())
                        for g in SIGNAL_VALUES} for s in S_LEVELS}
                bn.reliability[src] = round(
                    sum(bn.sensor_cpt[src][s][s] for s in S_LEVELS) / len(S_LEVELS), 3)
            for s in S_LEVELS:
                t = sum(cnt_out[s].values())
                bn.outcome_cpt[s] = {o: cnt_out[s][o] / t for o in OUTCOMES}
            historique.append(round(ll, 4))
            if prev_ll is not None and abs(ll - prev_ll) < tol:
                prev_ll = ll; break
            prev_ll = ll
        self.save_cpts(bn)
        return bn, len(samples), {"iterations": len(historique),
                                  "log_vraisemblance": historique,
                                  "avertissement": "Ajustement in-sample. Aucune validation held-out."}

    def save_cpts(self, bn):
        self.cpt_file.write_text(json.dumps(
            {"prior": bn.prior, "sensor": bn.sensor_cpt,
             "outcome": bn.outcome_cpt, "reliability": bn.reliability},
            indent=2), encoding="utf-8")

    def load_cpts(self):
        if self.cpt_file.exists():
            try: return json.loads(self.cpt_file.read_text())
            except Exception: pass
        return {}

    def log_loss(self):
        done = self.completed()
        if not done: return None
        ll = 0.0
        for x in done:
            p = (x.get("outcome_probs") or {}).get(x["actual"], 0.0) / 100.0
            ll += -math.log(max(1e-12, min(1.0, p)))
        return {"n": len(done), "log_loss": round(ll / len(done), 5),
                "baseline_uniforme": round(math.log(3), 5)}


# ═══════════════════════════════════════ GAMES — expectimax

class ExpectimaxDecision:
    FRACTIONS = [0.0, 0.10, 0.25, 0.50, 1.0]
    PLAFOND_PCT = 0.05   # CHOIX : mise max 5 % de la bankroll, tous critères confondus

    @staticmethod
    def _util(after): return math.log(max(after, 1.0))

    def evaluate(self, probs, odd, market, bankroll, kelly_full):
        plafond = bankroll * self.PLAFOND_PCT
        table = []
        for f in self.FRACTIONS:
            stake = round(min(kelly_full * f, plafond), 2)
            eu, worst = 0.0, None
            for o in OUTCOMES:
                p = probs.get(o, 0) / 100.0
                gain = stake * (odd - 1) if o == market else -stake
                after = bankroll + gain
                eu += p * self._util(after)
                worst = after if worst is None else min(worst, after)
            table.append({"fraction": f, "stake": stake,
                          "expectimax": round(eu, 5), "maximin": round(worst, 2)})
        uniq = {r["stake"]: r for r in table}
        table = list(uniq.values())
        return (table, max(table, key=lambda r: r["expectimax"]),
                max(table, key=lambda r: r["maximin"]))


# ═══════════════════════════════════════ SOCIETY — équité

class FairnessAudit:
    THRESHOLD = 0.15
    N_MIN = 10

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
        acc_f = round(fav_ok / fav_n, 4) if fav_n else None
        acc_u = round(und_ok / und_n, 4) if und_n else None
        gap = round(abs(acc_f - acc_u), 4) if (acc_f is not None and acc_u is not None) else None
        alert = (gap is not None and gap > self.THRESHOLD
                 and fav_n >= self.N_MIN and und_n >= self.N_MIN)
        return {"n_favori": fav_n, "acc_favori": acc_f, "n_outsider": und_n,
                "acc_outsider": acc_u, "gap": gap, "alerte_biais": alert,
                "interpretable": fav_n >= self.N_MIN and und_n >= self.N_MIN}


# ═══════════════════════════════════════ DATA AGENT

class DataAgent:
    BASE_URL = "https://v3.football.api-sports.io"

    def __init__(self, api_key, trace, mdp):
        self.api_key = api_key; self.trace = trace; self.mdp = mdp
        self.session = requests.Session()
        self.session.headers.update({"x-apisports-key": api_key})
        self.quota_remaining = 7500; self.quota_total = 7500
        self.last_errors = []
        self.mdp_decisions = []

    def _push_error(self, m):
        self.last_errors.append(str(m)[:120]); self.last_errors = self.last_errors[-10:]

    def _cache_key(self, ep, pr):
        return hashlib.md5(f"{ep}:{json.dumps(pr, sort_keys=True)}".encode()).hexdigest()

    def _load_cache(self, k):
        cf, mf = CACHE_DIR / f"{k}.json", CACHE_DIR / f"{k}.meta"
        if not cf.exists() or not mf.exists(): return None
        try:
            meta = json.loads(mf.read_text())
            if time.time() - meta.get("timestamp", 0) > meta.get("ttl", 0): return None
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_cache(self, k, d, ttl):
        try:
            (CACHE_DIR / f"{k}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            (CACHE_DIR / f"{k}.meta").write_text(json.dumps({"timestamp": time.time(), "ttl": ttl}))
        except Exception as e:
            self._push_error(f"cache_save: {e}")

    def purge_cache(self):
        n = 0
        for f in list(CACHE_DIR.glob("*.json")) + list(CACHE_DIR.glob("*.meta")):
            try: f.unlink(); n += 1
            except Exception: pass
        return n

    def status(self):
        d, st = self._request("status", {}, ttl=300)
        if not d or str(st).startswith("error"): return False, {"error": st}
        r = d.get("response", {}) or {}
        sub, req = r.get("subscription", {}) or {}, r.get("requests", {}) or {}
        return True, {"plan": sub.get("plan"), "active": sub.get("active"),
                      "used": req.get("current"), "limit_day": req.get("limit_day")}

    def _request(self, endpoint, params=None, ttl=TTL_NORMAL):
        params = params or {}
        key = self._cache_key(endpoint, params)
        cached = self._load_cache(key)
        state, action, val = self.mdp.decide(self.quota_remaining, cached is not None)
        self.mdp_decisions.append({"endpoint": endpoint, "state": state,
                                   "action": action, "V": val})
        self.mdp_decisions = self.mdp_decisions[-40:]
        self.trace.log("DataAgent", f"mdp:{endpoint}",
                       {"state": state, "action": action, "V": val}, 1.0,
                       f"π*(s)={action} par value iteration")
        if action == "serve_cache" and cached is not None:
            return cached, "cache"
        if action == "skip" and cached is None:
            return None, "error:skip"
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(f"{self.BASE_URL}/{endpoint}", params=params, timeout=20)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt); continue
                break
            except Exception as e:
                if attempt == 2:
                    self._push_error(f"{endpoint}: {e}"); return None, f"error:{e}"
                time.sleep(2 ** attempt)
        if resp is None:
            self._push_error(f"{endpoint}: aucune réponse"); return None, "error:no_response"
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
        if not (tid and lid and season): return None
        for s in (season, season - 1, season + 1):
            d, st = self._request("teams/statistics",
                                  {"team": tid, "league": lid, "season": s}, ttl=TTL_LONG)
            if not d or st == "empty": continue
            r = d.get("response")
            if not isinstance(r, dict): continue
            fx = r.get("fixtures", {}) or {}
            if (fx.get("played") or {}).get("total", 0) < 1: continue
            g = r.get("goals", {}) or {}
            try:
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
            except Exception:
                continue
        return None

    def get_head_to_head(self, t1, t2, last=5):
        d, st = self._request("fixtures/headtohead", {"h2h": f"{t1}-{t2}", "last": last})
        return ((d or {}).get("response", []) or []), st

    def get_injuries(self, fid):
        d, _ = self._request("injuries", {"fixture": fid}); return (d or {}).get("response", []) or []

    def get_odds(self, fid):
        d, _ = self._request("odds", {"fixture": fid}); return (d or {}).get("response", []) or []

    def get_team_profile(self, tid, n_matches=3, league_id=None):
        if not tid: return None
        p = {"team": tid, "status": "FT", "last": n_matches * 3}
        if league_id: p["league"] = league_id
        fx = self.get_fixtures(**p)
        fin = [f for f in fx if ((f.get("fixture") or {}).get("status") or {}).get("short") == "FT"]
        stats_list = []
        for f in fin[:n_matches * 2]:
            fid = (f.get("fixture") or {}).get("id")
            if not fid: continue
            ts = self.get_fixture_statistics(fid).get(tid)
            if not ts: continue
            if ts.get("Ball Possession") is None: continue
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


# ═══════════════════════════════════════ POISSON — capteur

def poisson_pmf(k, lam):
    if lam <= 0: return 1.0 if k == 0 else 0.0
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def poisson_predict(ha, ad, aa, hd, mu=MU_LIGUE, home_adv=HOME_ADV, max_goals=8):
    """
    CORRECTION 3 : forme Maher/Dixon-Coles.
        A_home = ha/mu ; D_away = ad/mu ; lambda_home = mu * A_home * D_away * home_adv
                                                     = ha*ad/mu * home_adv
    Sans la division par mu, lambda est surestimé d'environ 50 %.
    mu est un CHOIX déclaré, à calibrer sur la ligue.
    """
    mu = max(0.3, float(mu))
    lh = max(0.05, (ha * ad / mu) * home_adv)
    la = max(0.05, (aa * hd / mu))
    p1 = pn = p2 = pu = masse = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = poisson_pmf(i, lh) * poisson_pmf(j, la)
            masse += p
            if i > j: p1 += p
            elif i == j: pn += p
            else: p2 += p
            if i + j < 2.5: pu += p
    z = masse or 1.0
    return {"1": round(100 * p1 / z, 2), "N": round(100 * pn / z, 2),
            "2": round(100 * p2 / z, 2), "over25": round(100 * (1 - pu / z), 2),
            "lambda_home": round(lh, 3), "lambda_away": round(la, 3),
            "masse": round(masse, 5), "mu_utilise": mu}


def discret_signal(d, thresh):
    return 1 if d > thresh else (-1 if d < -thresh else 0)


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


# ═══════════════════════════════════════ LLM

class LLMAgent:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    KEY_URL = "https://openrouter.ai/api/v1/key"
    GUARD = ("GARDE-FOU NON NÉGOCIABLE : ne recommande jamais une mise que le moteur refuse ; "
             "n'invente aucun chiffre, aucune blessure, aucune composition ; "
             "n'annonce aucune performance ni gain de précision ; aucun combiné.\n\n")
    SYSTEM = ("Analyste quantitatif. Tu décris les champs fournis, rien d'autre. "
              "Donnée absente = DONNÉES INSUFFISANTES. Markdown. Trois phrases maximum.")

    def __init__(self, key, model, trace):
        self.api_key = key; self.model = model; self.trace = trace

    def verify_key(self):
        if not self.api_key: return False, "Aucune clé OpenRouter."
        try:
            r = requests.get(self.KEY_URL, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=15)
            if r.status_code == 401: return False, "Clé rejetée (401) : régénérez-la."
            if r.status_code == 403: return False, "Clé interdite (403) : restrictions IP/domaine."
            r.raise_for_status()
            d = r.json().get("data") or {}
            return True, (f"Clé valide · label={d.get('label')} · "
                          f"usage=${float(d.get('usage', 0)):.4f} · limite={d.get('limit') or 'illimité'}")
        except Exception as e:
            return False, f"Erreur test : {str(e)[:80]}"

    def generate(self, info, analysis):
        if not self.api_key: return "⚠️ Clé OpenRouter absente : synthèse désactivée."
        try:
            r = requests.post(self.BASE_URL,
                              headers={"Authorization": f"Bearer {self.api_key}",
                                       "Content-Type": "application/json"},
                              json={"model": self.model,
                                    "messages": [{"role": "system", "content": self.GUARD + self.SYSTEM},
                                                 {"role": "user", "content": self._build_user(info, analysis)}],
                                    "temperature": 0.2, "max_tokens": 700}, timeout=60)
            if r.status_code == 401:
                return "⚠️ Clé OpenRouter rejetée (401). Testez la clé puis régénérez-la."
            r.raise_for_status()
            c = (r.json().get("choices") or [{}])[0].get("message", {}).get("content")
            return c.strip() if c else "⚠️ Le modèle n'a renvoyé aucun texte."
        except Exception as e:
            return f"⚠️ Erreur LLM : {str(e)[:120]}"

    def _build_user(self, info, an):
        bn, dec = an["bn"], an["decision"]
        choisi = dec.get("chosen") or {}
        return "\n".join([
            f"# {info['home']} vs {info['away']} ({info['league']})", "",
            "## Posterior BN sur Strength (latent)",
            f"- posterior : {bn['posterior']}",
            f"- probabilités issue : {bn['outcome']}",
            f"- signaux capteurs : {bn['signals']}",
            f"- fiabilités : {bn['reliabilities']}", "",
            "## Décision moteur (autoritaire)",
            f"- marché={dec.get('market')} cote={dec.get('odd')} mise={choisi.get('stake')}",
            f"- value bet : {'oui' if dec.get('value_bets') else 'non'}", "",
            "Trois phrases maximum, sans répéter les chiffres, en signalant les incertitudes."])


# ═══════════════════════════════════════ PARENT AGENT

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
                       {"policy": self.mdp.policy, "iterations": self.mdp.iterations_faites,
                        "cpts_apprises": bool(self.learning.load_cpts())},
                       1.0, "MDP résolu par value iteration ; BN chargé")

    def _signals(self, data):
        sig = {}
        bh, ba = data.get("bilan_home"), data.get("bilan_away")
        if bh and ba:
            p = poisson_predict(max(bh["goals_for_avg"], .2), max(ba["goals_against_avg"], .2),
                                max(ba["goals_for_avg"], .2), max(bh["goals_against_avg"], .2))
            data["poisson"] = p
            sig["poisson"] = discret_signal(p["1"] - p["2"], 8)
        ph, pa = data.get("profil_home"), data.get("profil_away")
        if ph and pa and ph.get("possession_avg") is not None and pa.get("possession_avg") is not None:
            d = (ph["possession_avg"] - pa["possession_avg"]) / 100.0
            eff_h = (ph.get("shots_on_target_avg") or 0) / max(ph.get("shots_avg") or 1, 1)
            eff_a = (pa.get("shots_on_target_avg") or 0) / max(pa.get("shots_avg") or 1, 1)
            sig["profile"] = discret_signal(d + 0.25 * (eff_h - eff_a), 0.05)
        h2h = data.get("h2h") or []
        if h2h:
            hid, aid = data.get("_hid"), data.get("_aid")
            wh = wa = 0
            for m in h2h:
                g = m.get("goals") or {}
                hg, ag = g.get("home"), g.get("away")
                if hg is None or ag is None: continue
                t = m.get("teams") or {}
                home_id = (t.get("home") or {}).get("id")
                gh_for_h = hg if home_id == hid else ag
                gh_for_a = ag if home_id == hid else hg
                if gh_for_h > gh_for_a: wh += 1
                elif gh_for_a > gh_for_h: wa += 1
            sig["h2h"] = discret_signal(wh - wa, 1)
        inj = data.get("injuries") or []
        if inj:
            hid, aid = data.get("_hid"), data.get("_aid")
            nh = sum(1 for i in inj if (i.get("team") or {}).get("id") == hid)
            na = sum(1 for i in inj if (i.get("team") or {}).get("id") == aid)
            sig["injuries"] = discret_signal(na - nh, 1)
        return sig

    def analyze_fixture(self, fixture, bankroll=50000.0):
        fx = fixture.get("fixture", {}) or {}
        teams = fixture.get("teams", {}) or {}
        league = fixture.get("league", {}) or {}
        fid, lid, season = fx.get("id"), league.get("id"), league.get("season")
        hid = (teams.get("home") or {}).get("id")
        aid = (teams.get("away") or {}).get("id")
        self.trace.log("ParentAgent", "start", {"fixture_id": fid}, 1.0, "Pipeline v14")

        data = {"_hid": hid, "_aid": aid,
                "bilan_home": self.data_agent.get_team_season_statistics(hid, lid, season),
                "bilan_away": self.data_agent.get_team_season_statistics(aid, lid, season),
                "profil_home": self.data_agent.get_team_profile(hid, league_id=lid),
                "profil_away": self.data_agent.get_team_profile(aid, league_id=lid),
                "injuries": self.data_agent.get_injuries(fid) if fid else []}
        h2h_list, h2h_status = self.data_agent.get_head_to_head(hid, aid) if (hid and aid) else ([], "skip")
        data["h2h"] = h2h_list

        odds = {}
        if fid:
            for entry in self.data_agent.get_odds(fid):
                for bk in (entry.get("bookmakers") or []):
                    for bet in (bk.get("bets") or []):
                        if bet.get("name") != "Match Winner": continue
                        for v in (bet.get("values") or []):
                            m = {"Home": "1", "Draw": "N", "Away": "2"}
                            if v.get("value") in m:
                                try: odds[m[v["value"]]] = float(v["odd"])
                                except (TypeError, ValueError): pass
                        if odds: break
                    if odds: break
                if odds: break
        data["odds"] = odds

        signals = self._signals(data)
        posterior, outcome = self.bn.infer(signals)
        self.trace.log("ModelAgent(BN)", "inference",
                       {"posterior": posterior, "outcome": outcome}, 0.9,
                       "Élimination de variables sur Strength latent")

        facts, margin = [], None
        if odds and all(k in odds for k in OUTCOMES):
            margin = round((sum(1 / odds[k] for k in OUTCOMES) - 1) * 100, 2)
        best_market, best_odd, best_ev, kelly_full = None, None, 0.0, 0.0
        for o in OUTCOMES:
            if o in odds:
                ev = (outcome[o] / 100.0) * odds[o] - 1
                if ev > best_ev:
                    best_ev, best_market, best_odd = ev, o, odds[o]
        if best_market:
            b = best_odd - 1
            p = outcome[best_market] / 100.0
            kelly_full = round(max(0.0, (b * p - (1 - p)) / b) * bankroll, 2) if b > 0 else 0.0
            facts += ["ev_pos" if best_ev > 0 else "~ev_pos",
                      "prob_gt_implied" if p > 1 / best_odd else "~prob_gt_implied",
                      "value_bet" if best_ev > 0 else "~value_bet",
                      "stake_pos" if kelly_full > 0 else "~stake_pos",
                      "coherent_probs"]
        consistent, cons_msg = PropLogic.is_consistent(DOMAIN_KB, facts)
        proof_msg = None
        if "stake_pos" in facts:
            _, proof_msg = PropLogic.entails(
                DOMAIN_KB + [tuple([PropLogic.lit(f)]) for f in facts], ["prob_gt_implied"])
        self.trace.log("LogicAgent", "resolution",
                       {"consistent": consistent, "proof": proof_msg},
                       1.0 if consistent else 0.0, cons_msg)

        decision = {"market": best_market, "odd": best_odd, "kelly_full": kelly_full,
                    "margin": margin, "expectimax": [], "chosen": None, "maximin": None,
                    "value_bets": [], "total_exposure": 0.0}
        if best_market and best_ev > 0 and consistent:
            table, best_eu, best_mm = self.expectimax.evaluate(
                outcome, best_odd, best_market, bankroll, kelly_full)
            decision.update({"expectimax": table, "chosen": best_eu, "maximin": best_mm,
                             "total_exposure": best_eu["stake"]})
            if best_eu["stake"] > 0:
                decision["value_bets"] = [{
                    "outcome": best_market, "model_prob": outcome[best_market],
                    "implied_prob": round(100 / best_odd, 2), "odd": best_odd,
                    "edge": round(outcome[best_market] - 100 / best_odd, 2),
                    "ev": round(best_ev, 4), "stake": best_eu["stake"],
                    "recommendation": "💰 BET" if best_ev > 0.05 else "🤔 CONSIDER"}]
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
        llm_text = self.llm_agent.generate(info, {
            "bn": {"posterior": posterior, "outcome": outcome, "signals": signals,
                   "reliabilities": self.bn.reliability}, "decision": decision})

        return {"fixture_id": fid, "home": info["home"], "away": info["away"],
                "league": info["league"], "season": season, "date": fx.get("date", ""),
                "home_logo": (teams.get("home") or {}).get("logo"),
                "away_logo": (teams.get("away") or {}).get("logo"),
                **{k: v for k, v in data.items() if not k.startswith("_")},
                "h2h_status": h2h_status,
                "style_home": classify_team_style(data.get("profil_home")),
                "style_away": classify_team_style(data.get("profil_away")),
                "bn": {"posterior": posterior, "outcome": outcome, "signals": signals,
                       "reliabilities": self.bn.reliability},
                "logic": {"consistent": consistent, "msg": cons_msg, "proof": proof_msg},
                "decision": decision, "fairness": fair,
                "learning": {"n_completed": self.learning.count_completed(),
                             "n_pending": len(self.learning.pending()),
                             "threshold": LEARNING_MIN_SAMPLES,
                             "ratio": self.learning.ratio_parametres(),
                             "log_loss": self.learning.log_loss()},
                "diag": diag, "llm_analysis": llm_text, "trace": self.trace.last(25)}

    def save_trace(self): return self.trace.save()


# ═══════════════════════════════════════ AUTO-TESTS

def autotests():
    r = []
    def add(n, ok, d=""): r.append({"test": n, "ok": bool(ok), "detail": str(d)})

    t = TraceManager(); t.log("A", "b", {"x": 1}, 0.75, "raison")
    d = t.last(1)[0]
    add("T1 TraceLog champs non décalés",
        d["agent"] == "A" and d["action"] == "b" and d["confidence"] == 0.75,
        f"agent={d['agent']} conf={d['confidence']}")

    m = MDPSolver()
    s1, a1, _ = m.decide(7000, True)
    s0, a0, _ = m.decide(100, False)
    add("T2 politique MDP non dégénérée", a1 == "serve_cache" and a0 != "serve_cache",
        f"cache frais+quota haut → {a1} ; cache périmé+quota bas → {a0}")

    p = poisson_predict(1.4, 1.4, 1.4, 1.4)
    attendu = 1.4 * 1.4 / MU_LIGUE * HOME_ADV
    add("T3 lambda Maher (÷mu)", abs(p["lambda_home"] - attendu) < 0.01,
        f"λ={p['lambda_home']} attendu={attendu:.3f}")
    add("T4 somme 1N2 = 100", abs(p["1"] + p["N"] + p["2"] - 100) < 0.05,
        f"{p['1']+p['N']+p['2']:.3f}")
    add("T5 masse Poisson ≥ 0.999", p["masse"] >= 0.999, p["masse"])

    bn = BayesianNetwork()
    post, out = bn.infer({"poisson": 1, "profile": 1})
    add("T6 posterior normalisé", abs(sum(post.values()) - 1) < 1e-3, sum(post.values()))
    add("T7 outcome normalisé", abs(sum(out.values()) - 100) < 0.05, sum(out.values()))
    add("T8 signaux favorables ⇒ P(1) > P(2)", out["1"] > out["2"], f"{out['1']} vs {out['2']}")

    kb = [PropLogic.clause("~a", "b"), PropLogic.clause("a")]
    ok, msg = PropLogic.entails(kb, ["b"])
    add("T9 résolution prouve b", ok, msg)
    ok2, _ = PropLogic.entails(kb, ["~b"])
    add("T10 résolution ne prouve pas ~b", not ok2, "")
    cons, _ = PropLogic.is_consistent([PropLogic.clause("a")], ["~a"])
    add("T11 incohérence détectée", not cons, "")

    f = FairnessAudit().audit([{"actual": "1", "outcome_probs": {"1": 70, "N": 20, "2": 10}}])
    add("T12 équité sans crash si outsider vide",
        f["acc_outsider"] is None and f["gap"] is None, f)

    add("T13 paramètres BN comptés", bn.n_parameters() == 3 + 9 + 36, bn.n_parameters())
    return r