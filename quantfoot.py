"""
QuantFoot — moteur d'analyse statistique du football.
Version révisée : validation des probabilités, historique antérieur au match,
résolution à trois états, comptage des paramètres libres et évaluation log-loss.
Aucune recommandation de mise ou de pari.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import requests

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = BASE_DIR / "cache"
LEARN_DIR = BASE_DIR / "learning"
LOG_DIR = BASE_DIR / "logs"
for _directory in (CACHE_DIR, LEARN_DIR, LOG_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

TTL_EMPTY, TTL_NORMAL, TTL_LONG = 60, 3600, 86400
S_LEVELS = [-1, 0, 1]
OUTCOMES = ["1", "N", "2"]
SIGNAL_VALUES = [-1, 0, 1]
SENSOR_NAMES = ["poisson", "profile", "h2h", "injuries"]
MU_LIGUE = 1.35
HOME_ADV = 1.12
PARAMETER_OBSERVATION_RATIO_MAX = 0.10


def _valid_distribution(values, expected_keys, tolerance=1e-6):
    if not isinstance(values, dict) or set(values) != set(expected_keys):
        return False
    try:
        nums = [float(values[k]) for k in expected_keys]
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(x) and x >= 0 for x in nums) and abs(sum(nums) - 1.0) <= tolerance


def validate_outcome_percentages(probs):
    if not isinstance(probs, dict) or set(probs) != set(OUTCOMES):
        return False
    try:
        values = [float(probs[k]) for k in OUTCOMES]
    except (TypeError, ValueError):
        return False
    return (all(math.isfinite(x) and 0 <= x <= 100 for x in values)
            and abs(sum(values) - 100.0) <= 0.05)


@dataclass
class TraceLog:
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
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
    def __init__(self):
        self.traces: List[TraceLog] = []

    def log(self, agent, action, data=None, confidence=0.0, reasoning=""):
        self.traces.append(TraceLog(agent=agent, action=action, data=data or {},
                                    confidence=float(confidence), reasoning=reasoning))
        self.traces = self.traces[-500:]

    def last(self, n=25):
        return [t.to_dict() for t in self.traces[-n:]]

    def save(self, filename=None):
        filename = filename or f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        path = LOG_DIR / filename
        path.write_text(json.dumps([t.to_dict() for t in self.traces],
                                   indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def clear(self):
        self.traces.clear()


class MDPSolver:
    """Politique de cache illustrative. Récompenses = paramètres de conception."""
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
        self.policy = {s: "skip" for s in self.states}
        self.iterations_faites = 0
        self._value_iteration(300, 1e-8)

    def _reward(self, state, action):
        q, fresh = state
        if action == "serve_cache":
            return self.R_CACHE_FRESH if fresh else self.R_CACHE_STALE
        if action == "fetch":
            return 10 * self.P_FETCH_OK - (1 - self.P_FETCH_OK) - self.COUT_FETCH[q]
        return self.R_SKIP

    def _transition(self, state, action):
        q, fresh = state
        if action in ("serve_cache", "skip"):
            return [(1.0, state)]
        return [(self.P_FETCH_OK, (max(0, q - 1), 1)),
                (1 - self.P_FETCH_OK, (q, 0))]

    def _value_iteration(self, max_iter, tol):
        for i in range(max_iter):
            new_values, new_policy = {}, {}
            for state in self.states:
                candidates = {}
                for action in self.ACTIONS:
                    candidates[action] = self._reward(state, action) + self.GAMMA * sum(
                        p * self.V[next_state]
                        for p, next_state in self._transition(state, action))
                best_action = max(candidates, key=candidates.get)
                new_values[state] = candidates[best_action]
                new_policy[state] = best_action
            delta = max(abs(new_values[s] - self.V[s]) for s in self.states)
            self.V, self.policy = new_values, new_policy
            self.iterations_faites = i + 1
            if delta < tol:
                break

    def decide(self, quota_remaining, cache_fresh):
        q = 0 if quota_remaining < 500 else (1 if quota_remaining < 3000 else 2)
        state = (q, int(bool(cache_fresh)))
        return state, self.policy[state], round(self.V[state], 3)

    def table(self):
        return [{"etat": f"quota={s[0]}, cache={'frais' if s[1] else 'périmé'}",
                 "action": self.policy[s], "V": round(self.V[s], 3)}
                for s in self.states]


class PropLogic:
    """Résolution propositionnelle : résultat True/False/None (inconnu)."""
    @staticmethod
    def lit(text):
        return ("neg", text[1:]) if text.startswith("~") else ("pos", text)

    @staticmethod
    def negate(literal):
        return ("neg", literal[1]) if literal[0] == "pos" else ("pos", literal[1])

    @classmethod
    def clause(cls, *literals):
        return tuple(sorted(set(cls.lit(x) for x in literals)))

    @staticmethod
    def _tautology(clause):
        s = set(clause)
        return any(PropLogic.negate(lit) in s for lit in clause)

    @classmethod
    def resolve_all(cls, c1, c2):
        resolvents = []
        for literal in c1:
            opposite = cls.negate(literal)
            if opposite in c2:
                result = tuple(sorted((set(c1) - {literal}) | (set(c2) - {opposite})))
                if not cls._tautology(result) and result not in resolvents:
                    resolvents.append(result)
        return resolvents

    @classmethod
    def _saturate(cls, clauses, borne=6000):
        seen = set(tuple(sorted(set(c))) for c in clauses)
        if any(cls._tautology(c) for c in seen):
            seen = {c for c in seen if not cls._tautology(c)}
        if () in seen:
            return "inconsistent", "Clause vide présente", seen
        for _ in range(borne):
            new = set()
            pool = list(seen)
            for c1, c2 in itertools.combinations(pool, 2):
                for resolvent in cls.resolve_all(c1, c2):
                    if not resolvent:
                        return "inconsistent", "Réfutation : clause vide dérivée", seen
                    if resolvent not in seen:
                        new.add(resolvent)
            if not new:
                return "consistent", "Saturation complète sans contradiction", seen
            seen.update(new)
        return "unknown", "Limite de résolution atteinte : résultat inconnu", seen

    @classmethod
    def entails(cls, kb, query_lits, borne=6000):
        clauses = list(kb) + [(cls.negate(cls.lit(q)),) for q in query_lits]
        status, message, _ = cls._saturate(clauses, borne)
        return status == "inconsistent", message if status != "unknown" else "Preuve inconnue : " + message

    @classmethod
    def is_consistent(cls, kb, facts, borne=6000):
        clauses = list(kb) + [(cls.lit(f),) for f in facts]
        status, message, _ = cls._saturate(clauses, borne)
        if status == "consistent":
            return True, message, status
        if status == "inconsistent":
            return False, message, status
        return None, message, status


DOMAIN_KB = [
    PropLogic.clause("~coherent_probs", "model_valid"),
]


class BayesianNetwork:
    """
    Factorisation : P(S) P(Y|S) produit_i P(X_i|S).
    Hypothèse : capteurs conditionnellement indépendants sachant S.
    Les CPT par défaut sont des choix de conception, non des estimations.
    """
    def __init__(self, cpts=None):
        cpts = cpts or {}
        self.prior = {int(k): float(v) for k, v in (cpts.get("prior") or {}).items()}
        if not _valid_distribution(self.prior, S_LEVELS):
            self.prior = {s: 1 / 3 for s in S_LEVELS}
        self.reliability = cpts.get("reliability") or {
            "poisson": .70, "profile": .55, "h2h": .50, "injuries": .60}
        self.sensor_cpt = {}
        for src, table in (cpts.get("sensor") or {}).items():
            self.sensor_cpt[src] = {
                int(s): {int(g): float(p) for g, p in row.items()}
                for s, row in table.items()}
        self.outcome_cpt = {}
        for s, row in (cpts.get("outcome") or {}).items():
            self.outcome_cpt[int(s)] = {o: float(row[o]) for o in OUTCOMES if o in row}
        if not self._valid_outcome_cpt(self.outcome_cpt):
            defaults = {-1: (.24, .28, .48), 0: (.36, .30, .34), 1: (.48, .28, .24)}
            self.outcome_cpt = {s: dict(zip(OUTCOMES, defaults[s])) for s in S_LEVELS}

    @staticmethod
    def _valid_outcome_cpt(table):
        return all(_valid_distribution(table.get(s), OUTCOMES) for s in S_LEVELS)

    def _sensor_cpt_for(self, source):
        table = self.sensor_cpt.get(source)
        if table and all(_valid_distribution(table.get(s), SIGNAL_VALUES) for s in S_LEVELS):
            return table
        reliability = float(self.reliability.get(source, .5))
        if not math.isfinite(reliability) or not 0 <= reliability <= 1:
            reliability = .5
        result = {}
        for state in S_LEVELS:
            row = {state: reliability}
            for signal in SIGNAL_VALUES:
                if signal != state:
                    row[signal] = (1 - reliability) / 2
            result[state] = row
        return result

    def n_parameters(self):
        # Paramètres libres des lignes normalisées : K-1 par ligne.
        prior = len(S_LEVELS) - 1
        outcome = len(S_LEVELS) * (len(OUTCOMES) - 1)
        sensors = len(SENSOR_NAMES) * len(S_LEVELS) * (len(SIGNAL_VALUES) - 1)
        return prior + outcome + sensors  # 2 + 6 + 24 = 32

    def infer(self, signals):
        likelihood = {}
        for state in S_LEVELS:
            p = self.prior[state]
            for source, signal in (signals or {}).items():
                if source not in SENSOR_NAMES or signal is None:
                    continue
                if signal not in SIGNAL_VALUES:
                    raise ValueError(f"Signal invalide pour {source}: {signal}")
                p *= self._sensor_cpt_for(source)[state][signal]
            likelihood[state] = p
        z = sum(likelihood.values())
        if not math.isfinite(z) or z <= 0:
            raise ValueError("Normalisation bayésienne impossible : vraisemblance nulle ou invalide.")
        posterior = {s: likelihood[s] / z for s in S_LEVELS}
        outcomes = {o: sum(self.outcome_cpt[s][o] * posterior[s] for s in S_LEVELS)
                    for o in OUTCOMES}
        z2 = sum(outcomes.values())
        if not math.isfinite(z2) or z2 <= 0:
            raise ValueError("Distribution des issues invalide.")
        outcomes = {o: 100 * outcomes[o] / z2 for o in OUTCOMES}
        if not validate_outcome_percentages(outcomes):
            raise ValueError("Les probabilités calculées ne sont pas valides.")
        return ({s: round(posterior[s], 6) for s in S_LEVELS},
                {o: round(outcomes[o], 2) for o in OUTCOMES})


class LearningModule:
    LAPLACE = 0.5

    def __init__(self):
        self.pred_file = LEARN_DIR / "predictions.json"
        self.cpt_file = LEARN_DIR / "cpts.json"

    def _load(self):
        try:
            data = json.loads(self.pred_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def _save(self, records):
        temp = self.pred_file.with_suffix(".tmp")
        temp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.pred_file)

    def record_prediction(self, fixture_id, signals, outcome_probs, fixture_date=None):
        if fixture_id is None or not validate_outcome_percentages(outcome_probs):
            return False
        records = self._load()
        if any(x.get("fixture_id") == fixture_id for x in records):
            return False
        records.append({"fixture_id": fixture_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                        "fixture_date": fixture_date, "signals": signals,
                        "outcome_probs": outcome_probs, "actual": None})
        self._save(records[-2000:])
        return True

    def mark_result(self, fixture_id, actual, result_data=None):
        """Associe un résultat réel à une prédiction, sans doublon."""
        if actual not in OUTCOMES:
            return False
        records = self._load()
        for record in records:
            if str(record.get("fixture_id")) == str(fixture_id) and record.get("actual") is None:
                record["actual"] = actual
                record["result_timestamp"] = datetime.now(timezone.utc).isoformat()
                if result_data:
                    record["actual_score"] = result_data.get("score")
                    record["actual_status"] = result_data.get("status")
                self._save(records)
                return True
        return False

    def pending(self):
        return [x for x in self._load() if x.get("actual") is None]

    def completed(self):
        return [x for x in self._load() if x.get("actual") in OUTCOMES]

    def count_completed(self):
        return len(self.completed())

    def ratio_parametres(self):
        n = self.count_completed()
        p = BayesianNetwork().n_parameters()
        return {"n_echantillons": n, "n_parametres": p,
                "ratio": round(p / n, 4) if n else None,
                "minimum_requis": math.ceil(p / PARAMETER_OBSERVATION_RATIO_MAX),
                "suffisant": n >= math.ceil(p / PARAMETER_OBSERVATION_RATIO_MAX)}

    def fit_em(self, iterations=25, tol=1e-6):
        samples = self.completed()
        ratio = self.ratio_parametres()
        if not ratio["suffisant"]:
            return None, len(samples), {
                "motif": f"Ratio paramètres/observations insuffisant : minimum {ratio['minimum_requis']}.",
                "ratio": ratio}
        bn = BayesianNetwork(self.load_cpts())
        history, previous_ll = [], None
        for _ in range(iterations):
            prior_counts = {s: self.LAPLACE for s in S_LEVELS}
            sensor_counts = {src: {s: {g: self.LAPLACE for g in SIGNAL_VALUES}
                                   for s in S_LEVELS} for src in SENSOR_NAMES}
            outcome_counts = {s: {o: self.LAPLACE for o in OUTCOMES} for s in S_LEVELS}
            log_likelihood = 0.0
            for sample in samples:
                actual = sample.get("actual")
                signals = sample.get("signals") or {}
                weights = {}
                for state in S_LEVELS:
                    p = bn.prior[state] * bn.outcome_cpt[state][actual]
                    for src, signal in signals.items():
                        if src in SENSOR_NAMES and signal in SIGNAL_VALUES:
                            p *= bn._sensor_cpt_for(src)[state][signal]
                    weights[state] = p
                z = sum(weights.values())
                if z <= 0 or not math.isfinite(z):
                    return None, len(samples), {"motif": "Vraisemblance invalide pendant EM."}
                log_likelihood += math.log(z)
                weights = {s: weights[s] / z for s in S_LEVELS}
                for state, weight in weights.items():
                    prior_counts[state] += weight
                    outcome_counts[state][actual] += weight
                    for src, signal in signals.items():
                        if src in SENSOR_NAMES and signal in SIGNAL_VALUES:
                            sensor_counts[src][state][signal] += weight
            total = sum(prior_counts.values())
            bn.prior = {s: prior_counts[s] / total for s in S_LEVELS}
            bn.sensor_cpt = {}
            for src in SENSOR_NAMES:
                bn.sensor_cpt[src] = {}
                for state in S_LEVELS:
                    denom = sum(sensor_counts[src][state].values())
                    bn.sensor_cpt[src][state] = {
                        g: sensor_counts[src][state][g] / denom for g in SIGNAL_VALUES}
            for state in S_LEVELS:
                denom = sum(outcome_counts[state].values())
                bn.outcome_cpt[state] = {
                    o: outcome_counts[state][o] / denom for o in OUTCOMES}
            history.append(log_likelihood)
            if previous_ll is not None and abs(log_likelihood - previous_ll) < tol:
                break
            previous_ll = log_likelihood
        self.save_cpts(bn)
        return bn, len(samples), {
            "iterations": len(history), "log_vraisemblance": history,
            "avertissement": "Ajustement sur les données disponibles ; validation chronologique indépendante nécessaire."}

    def save_cpts(self, bn):
        data = {"prior": bn.prior, "sensor": bn.sensor_cpt,
                "outcome": bn.outcome_cpt, "reliability": bn.reliability}
        temp = self.cpt_file.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(self.cpt_file)

    def load_cpts(self):
        try:
            return json.loads(self.cpt_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def log_loss(self):
        records = self.completed()
        if not records:
            return None
        losses = []
        for record in records:
            probs = record.get("outcome_probs") or {}
            if not validate_outcome_percentages(probs):
                continue
            p = float(probs[record["actual"]]) / 100
            losses.append(-math.log(max(p, 1e-15)))
        if not losses:
            return None
        return {"n": len(losses), "log_loss": round(sum(losses) / len(losses), 5),
                "baseline_uniforme": round(math.log(3), 5)}


class FairnessAudit:
    """Audit descriptif d'accuracy par confiance, pas une mesure de calibration."""
    N_MIN = 10

    def audit(self, samples):
        groups = {"confiance_haute": [], "confiance_basse": []}
        for sample in samples:
            probs = sample.get("outcome_probs") or {}
            actual = sample.get("actual")
            if actual not in OUTCOMES or not validate_outcome_percentages(probs):
                continue
            top = max(OUTCOMES, key=lambda key: probs[key])
            groups["confiance_haute" if probs[top] >= 50 else "confiance_basse"].append(
                int(top == actual))
        high, low = groups["confiance_haute"], groups["confiance_basse"]
        acc_h = sum(high) / len(high) if high else None
        acc_l = sum(low) / len(low) if low else None
        gap = abs(acc_h - acc_l) if acc_h is not None and acc_l is not None else None
        enough = len(high) >= self.N_MIN and len(low) >= self.N_MIN
        return {"n_favori": len(high), "acc_favori": acc_h,
                "n_outsider": len(low), "acc_outsider": acc_l,
                "gap_accuracy": gap, "interpretable": enough,
                "alerte_ecart_accuracy": bool(enough and gap is not None and gap > .15),
                "note": "Écart d'accuracy descriptif ; ce n'est pas un écart de calibration."}


class DataAgent:
    BASE_URL = "https://v3.football.api-sports.io"

    def __init__(self, api_key, trace, mdp):
        self.api_key, self.trace, self.mdp = api_key, trace, mdp
        self.session = requests.Session()
        self.session.headers.update({"x-apisports-key": api_key})
        self.quota_remaining = None
        self.quota_total = None
        self.last_errors = []
        self.mdp_decisions = []

    def _error(self, message):
        self.last_errors = (self.last_errors + [str(message)[:160]])[-10:]

    @staticmethod
    def _key(endpoint, params):
        raw = f"{endpoint}:{json.dumps(params, sort_keys=True)}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _load_cache(self, key):
        data_file, meta_file = CACHE_DIR / f"{key}.json", CACHE_DIR / f"{key}.meta"
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if time.time() - meta["timestamp"] > meta["ttl"]:
                return None
            return json.loads(data_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            return None

    def _save_cache(self, key, data, ttl):
        try:
            (CACHE_DIR / f"{key}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
            (CACHE_DIR / f"{key}.meta").write_text(
                json.dumps({"timestamp": time.time(), "ttl": ttl}), encoding="utf-8")
        except OSError as exc:
            self._error(f"Cache : {exc}")

    def purge_cache(self):
        removed = 0
        for path in list(CACHE_DIR.glob("*.json")) + list(CACHE_DIR.glob("*.meta")):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def _request(self, endpoint, params=None, ttl=TTL_NORMAL):
        params = params or {}
        key = self._key(endpoint, params)
        cached = self._load_cache(key)
        state, action, value = self.mdp.decide(
            self.quota_remaining if self.quota_remaining is not None else 7500,
            cached is not None)
        self.mdp_decisions.append({"endpoint": endpoint, "state": state,
                                   "action": action, "V": value})
        self.mdp_decisions = self.mdp_decisions[-40:]
        if action == "serve_cache" and cached is not None:
            return cached, "cache"
        if action == "skip" and cached is None:
            return None, "skip"
        response = None
        for attempt in range(3):
            try:
                response = self.session.get(f"{self.BASE_URL}/{endpoint}",
                                            params=params, timeout=20)
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                break
            except requests.RequestException as exc:
                if attempt == 2:
                    self._error(f"{endpoint}: {exc}")
                    return None, "error:network"
                time.sleep(2 ** attempt)
        if response is None:
            return None, "error:no_response"
        remaining = response.headers.get("x-ratelimit-requests-remaining")
        limit = response.headers.get("x-ratelimit-requests-limit")
        try:
            if remaining is not None:
                self.quota_remaining = int(remaining)
            if limit is not None:
                self.quota_total = int(limit)
        except ValueError:
            self._error("En-têtes quota API non numériques.")
        if response.status_code >= 400:
            self._error(f"{endpoint}: HTTP {response.status_code}")
            return None, f"error:HTTP{response.status_code}"
        try:
            data = response.json()
        except ValueError:
            self._error(f"{endpoint}: réponse JSON invalide")
            return None, "error:json"
        if data.get("errors"):
            self._error(f"{endpoint}: {data['errors']}")
            return None, "error:api"
        payload = data.get("response")
        empty = payload is None or (isinstance(payload, (list, dict)) and not payload)
        self._save_cache(key, data, TTL_EMPTY if empty else ttl)
        return data, "empty" if empty else "success"

    def status(self):
        data, status = self._request("status", {}, ttl=300)
        if not data:
            return False, {"error": status}
        result = data.get("response") or {}
        subscription = result.get("subscription") or {}
        requests_info = result.get("requests") or {}
        return True, {"plan": subscription.get("plan"),
                      "active": subscription.get("active"),
                      "used": requests_info.get("current"),
                      "limit_day": requests_info.get("limit_day")}

    def get_fixtures(self, **params):
        data, _ = self._request("fixtures", params)
        return (data or {}).get("response", []) or []

    def get_finished_fixtures(self, match_date):
        """Récupère les résultats officiels d'une journée (FT, AET ou PEN)."""
        data, status = self._request(
            "fixtures", {"date": match_date, "status": "FT-AET-PEN"}, ttl=300)
        if not data or status.startswith("error") or status == "skip":
            return [], status
        return (data.get("response") or []), status

    def get_fixture_statistics(self, fixture_id):
        data, status = self._request("fixtures/statistics", {"fixture": fixture_id})
        if not data or status == "empty":
            return {}
        output = {}
        for team_data in data.get("response", []) or []:
            team_id = (team_data.get("team") or {}).get("id")
            if not team_id:
                continue
            stats = {}
            for item in team_data.get("statistics", []) or []:
                name, value = item.get("type"), item.get("value")
                if isinstance(value, str) and value.endswith("%"):
                    try:
                        value = float(value[:-1])
                    except ValueError:
                        pass
                if name:
                    stats[name] = value
            output[team_id] = stats
        return output

    def get_team_season_statistics(self, team_id, league_id, season, before=None, n_matches=12):
        # Agrégation sur les seules rencontres terminées avant la date du match cible.
        # Aucun endpoint de statistiques de saison non daté n'est utilisé.
        if not team_id or not before:
            return None
        params = {"team": team_id, "last": max(20, n_matches * 2), "status": "FT"}
        if league_id:
            params["league"] = league_id
        fixtures = self.get_fixtures(**params)
        past = [m for m in fixtures if _fixture_before(m, before)]
        past.sort(key=lambda m: (m.get("fixture") or {}).get("date", ""), reverse=True)
        gf, ga, wins, draws, losses = [], [], 0, 0, 0
        for match in past[:n_matches]:
            goals = match.get("goals") or {}
            home_goals, away_goals = goals.get("home"), goals.get("away")
            home_id = (match.get("teams") or {}).get("home", {}).get("id")
            if not isinstance(home_goals, (int, float)) or not isinstance(away_goals, (int, float)):
                continue
            scored, conceded = ((home_goals, away_goals) if home_id == team_id
                                else (away_goals, home_goals))
            gf.append(scored)
            ga.append(conceded)
            wins += int(scored > conceded)
            draws += int(scored == conceded)
            losses += int(scored < conceded)
        if len(gf) < 3:
            return None
        return {"matches_played": len(gf), "wins": wins, "draws": draws, "losses": losses,
                "goals_for_avg": sum(gf) / len(gf),
                "goals_against_avg": sum(ga) / len(ga),
                "season_used": "fenêtre historique pré-match",
                "latest_source_date": (past[0].get("fixture") or {}).get("date")}

    def get_head_to_head(self, team1, team2, last=5, before=None):
        if not team1 or not team2:
            return [], "skip"
        data, status = self._request(
            "fixtures/headtohead", {"h2h": f"{team1}-{team2}", "last": last})
        matches = (data or {}).get("response", []) or []
        if before:
            matches = [m for m in matches if _fixture_before(m, before)]
        return matches, status

    def get_injuries(self, fixture_id):
        data, _ = self._request("injuries", {"fixture": fixture_id})
        return (data or {}).get("response", []) or []

    def get_odds(self, fixture_id):
        data, _ = self._request("odds", {"fixture": fixture_id})
        return (data or {}).get("response", []) or []

    def get_team_profile(self, team_id, n_matches=5, league_id=None, before=None):
        if not team_id or not before:
            return None
        params = {"team": team_id, "status": "FT", "last": max(10, n_matches * 3)}
        if league_id:
            params["league"] = league_id
        fixtures = self.get_fixtures(**params)
        past = [m for m in fixtures if _fixture_before(m, before)]
        past.sort(key=lambda m: (m.get("fixture") or {}).get("date", ""), reverse=True)
        collected = []
        for match in past:
            fid = (match.get("fixture") or {}).get("id")
            if not fid:
                continue
            stats = self.get_fixture_statistics(fid).get(team_id)
            if stats and stats.get("Ball Possession") is not None:
                collected.append(stats)
            if len(collected) >= n_matches:
                break
        if len(collected) < 2:
            return None

        def average(key):
            values = [s[key] for s in collected
                      if isinstance(s.get(key), (int, float)) and math.isfinite(s[key])]
            return round(sum(values) / len(values), 2) if values else None

        return {"possession_avg": average("Ball Possession"),
                "shots_avg": average("Total Shots"),
                "shots_on_target_avg": average("Shots on Goal"),
                "corners_avg": average("Corner Kicks"),
                "fouls_avg": average("Fouls"),
                "n_matches_analyzed": len(collected),
                "latest_source_date": (past[0].get("fixture") or {}).get("date") if past else None}


def _fixture_before(fixture, cutoff):
    raw = (fixture.get("fixture") or {}).get("date")
    if not raw:
        return False
    try:
        date = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        boundary = cutoff if isinstance(cutoff, datetime) else datetime.fromisoformat(
            str(cutoff).replace("Z", "+00:00"))
        if boundary.tzinfo is None:
            boundary = boundary.replace(tzinfo=timezone.utc)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return date < boundary
    except (ValueError, TypeError):
        return False


def poisson_pmf(k, lam):
    if not isinstance(k, int) or k < 0:
        raise ValueError("k doit être un entier positif ou nul.")
    if not math.isfinite(float(lam)) or lam < 0:
        raise ValueError("lambda doit être fini et positif ou nul.")
    return math.exp(-lam) * lam ** k / math.factorial(k) if lam else float(k == 0)


def poisson_predict(ha, ad, aa, hd, mu=MU_LIGUE, home_adv=HOME_ADV, max_goals=12):
    values = [ha, ad, aa, hd, mu, home_adv]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Les moyennes, μ et avantage domicile doivent être finis et non négatifs.")
    if mu <= 0 or home_adv <= 0 or max_goals < 1:
        raise ValueError("μ, avantage domicile et max_goals doivent être strictement positifs.")
    lambda_home = ha * ad / mu * home_adv
    lambda_away = aa * hd / mu
    if lambda_home <= 0 or lambda_away <= 0:
        raise ValueError("Les paramètres de Poisson doivent être strictement positifs.")
    p1 = pn = p2 = under25 = mass = 0.0
    for home_goals in range(max_goals + 1):
        ph = poisson_pmf(home_goals, lambda_home)
        for away_goals in range(max_goals + 1):
            probability = ph * poisson_pmf(away_goals, lambda_away)
            mass += probability
            if home_goals > away_goals:
                p1 += probability
            elif home_goals == away_goals:
                pn += probability
            else:
                p2 += probability
            if home_goals + away_goals < 3:
                under25 += probability
    if not math.isfinite(mass) or mass < 0.999:
        raise ValueError(f"Masse tronquée insuffisante ({mass:.6f}); augmenter max_goals.")
    return {"1": round(100 * p1 / mass, 2), "N": round(100 * pn / mass, 2),
            "2": round(100 * p2 / mass, 2),
            "over25": round(100 * (mass - under25) / mass, 2),
            "lambda_home": round(lambda_home, 4),
            "lambda_away": round(lambda_away, 4),
            "masse": round(mass, 6), "mu_utilise": mu}


def discret_signal(difference, threshold):
    return 1 if difference > threshold else (-1 if difference < -threshold else 0)


def classify_team_style(profile):
    if not profile:
        return "Données historiques insuffisantes"
    possession = profile.get("possession_avg")
    shots = profile.get("shots_avg")
    shots_on_target = profile.get("shots_on_target_avg")
    if possession is None or shots is None or shots_on_target is None:
        return "Données partielles"
    ratio = shots_on_target / max(shots, 1)
    if possession >= 55 and profile.get("corners_avg") is not None and profile["corners_avg"] >= 6:
        return "Dominateur"
    if possession <= 45 and ratio >= .35:
        return "Transitions rapides"
    if possession >= 55 and ratio < .30:
        return "Possession peu productive"
    return "Équilibré"


class LLMAgent:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    KEY_URL = "https://openrouter.ai/api/v1/key"

    def __init__(self, key, model, trace):
        self.api_key, self.model, self.trace = key, model, trace

    def verify_key(self):
        if not self.api_key:
            return False, "Clé OpenRouter absente."
        try:
            response = requests.get(self.KEY_URL,
                                    headers={"Authorization": f"Bearer {self.api_key}"},
                                    timeout=15)
            response.raise_for_status()
            data = response.json().get("data") or {}
            return True, f"Clé valide · label={data.get('label', 'non précisé')}"
        except requests.RequestException as exc:
            return False, f"Vérification impossible : {exc}"

    def generate(self, info, analysis):
        if not self.api_key:
            return "Synthèse LLM désactivée : aucune clé OpenRouter."
        system = ("Tu es un assistant d'analyse football. Décris uniquement les données "
                  "fournies. N'invente aucun fait, aucune blessure ni statistique. "
                  "Ne donne aucun conseil de pari ou de mise. Si les données sont absentes, "
                  "dis-le explicitement. Réponds en français en 4 phrases maximum.")
        payload = {"model": self.model, "temperature": 0.1, "max_tokens": 450,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": json.dumps(
                                    {"match": info, "analyse": analysis},
                                    ensure_ascii=False, default=str)}]}
        try:
            response = requests.post(
                self.BASE_URL,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"},
                json=payload, timeout=45)
            response.raise_for_status()
            content = (response.json().get("choices") or [{}])[0].get(
                "message", {}).get("content")
            return content.strip() if content else "Le modèle n'a renvoyé aucun texte."
        except requests.RequestException as exc:
            return f"Synthèse indisponible : {str(exc)[:160]}"


class QuantFootAgent:
    def __init__(self, api_key, openrouter_key="", llm_model="openai/gpt-4o-mini"):
        self.trace = TraceManager()
        self.mdp = MDPSolver()
        self.learning = LearningModule()
        self.fairness = FairnessAudit()
        self.data_agent = DataAgent(api_key, self.trace, self.mdp)
        self.llm_agent = LLMAgent(openrouter_key, llm_model, self.trace)
        self.bn = BayesianNetwork(self.learning.load_cpts())
        self.trace.log("QuantFoot", "initialisation",
                       {"parametres_libres_bn": self.bn.n_parameters()}, 1.0,
                       "Initialisation du moteur.")

    def _signals(self, data, fixture_date):
        signals = {}
        home, away = data.get("bilan_home"), data.get("bilan_away")
        # Pas de stats de saison non datées : leur usage historique est bloqué.
        ph, pa = data.get("profil_home"), data.get("profil_away")
        if home and away:
            try:
                pred = poisson_predict(home["goals_for_avg"], away["goals_against_avg"],
                                       away["goals_for_avg"], home["goals_against_avg"])
                data["poisson"] = pred
                signals["poisson"] = discret_signal(pred["1"] - pred["2"], 8)
            except (KeyError, TypeError, ValueError):
                pass
        if ph and pa and all(ph.get(k) is not None and pa.get(k) is not None
                             for k in ("possession_avg", "shots_avg", "shots_on_target_avg")):
            d = (ph["possession_avg"] - pa["possession_avg"]) / 100
            eff_h = ph["shots_on_target_avg"] / max(ph["shots_avg"], 1)
            eff_a = pa["shots_on_target_avg"] / max(pa["shots_avg"], 1)
            signals["profile"] = discret_signal(d + .25 * (eff_h - eff_a), .05)
        h2h = data.get("h2h") or []
        if h2h:
            hid, aid = data["_hid"], data["_aid"]
            home_wins = away_wins = 0
            for match in h2h:
                goals = match.get("goals") or {}
                gh, ga = goals.get("home"), goals.get("away")
                if gh is None or ga is None:
                    continue
                match_home_id = (match.get("teams") or {}).get("home", {}).get("id")
                home_goals, away_goals = (gh, ga) if match_home_id == hid else (ga, gh)
                home_wins += int(home_goals > away_goals)
                away_wins += int(away_goals > home_goals)
            signals["h2h"] = discret_signal(home_wins - away_wins, 1)
        # Les blessures pré-match ne sont pas supposées disponibles via cet endpoint
        # sans garantie de date de publication : capteur volontairement non alimenté.
        return signals

    def analyze_fixture(self, fixture, bankroll=None):
        fx = fixture.get("fixture") or {}
        teams = fixture.get("teams") or {}
        league = fixture.get("league") or {}
        fixture_date = fx.get("date")
        fixture_id = fx.get("id")
        home_team, away_team = teams.get("home") or {}, teams.get("away") or {}
        home_id, away_id = home_team.get("id"), away_team.get("id")
        self.trace.log("QuantFoot", "début_analyse", {"fixture_id": fixture_id}, 1.0,
                       "Analyse statistique descriptive.")
        data = {"_hid": home_id, "_aid": away_id,
                "bilan_home": self.data_agent.get_team_season_statistics(
                    home_id, league.get("id"), league.get("season"), before=fixture_date),
                "bilan_away": self.data_agent.get_team_season_statistics(
                    away_id, league.get("id"), league.get("season"), before=fixture_date),
                "profil_home": self.data_agent.get_team_profile(
                    home_id, league_id=league.get("id"), before=fixture_date),
                "profil_away": self.data_agent.get_team_profile(
                    away_id, league_id=league.get("id"), before=fixture_date),
                "injuries": [], "odds": {}, "poisson": None}
        h2h, h2h_status = self.data_agent.get_head_to_head(
            home_id, away_id, before=fixture_date)
        data["h2h"] = h2h
        signals = self._signals(data, fixture_date)
        posterior, outcome = self.bn.infer(signals)
        model_valid = validate_outcome_percentages(outcome)
        logic_facts = ["coherent_probs" if model_valid else "~coherent_probs"]
        consistent, logic_message, logic_status = PropLogic.is_consistent(
            DOMAIN_KB, logic_facts)
        self.learning.record_prediction(fixture_id, signals, outcome, fixture_date)
        fairness = self.fairness.audit(self.learning._load())
        diagnostics = {
            "bilan_home": "✅" if data["bilan_home"] else "❌",
            "bilan_away": "✅" if data["bilan_away"] else "❌",
            "profil_home": "✅" if data["profil_home"] else "❌",
            "profil_away": "✅" if data["profil_away"] else "❌",
            "injuries": "➖", "odds": "➖",
            "h2h": "✅" if h2h else ("➖" if h2h_status in ("empty", "skip") else "❌"),
            "poisson": "❌"
        }
        if data.get("poisson"):
            diagnostics["poisson"] = "✅"
        info = {"home": home_team.get("name", "?"), "away": away_team.get("name", "?"),
                "league": league.get("name", "?"), "date": fixture_date}
        llm_analysis = self.llm_agent.generate(
            info, {"posterior": posterior, "probabilites": outcome,
                   "signaux": signals, "diagnostics": diagnostics})
        self.trace.log("BN", "inférence", {"posterior": posterior, "issues": outcome},
                       1.0, "Probabilités issues de la structure bayésienne déclarée.")
        return {
            "fixture_id": fixture_id, "home": info["home"], "away": info["away"],
            "league": info["league"], "date": fixture_date,
            "home_logo": home_team.get("logo"), "away_logo": away_team.get("logo"),
            "bilan_home": data["bilan_home"], "bilan_away": data["bilan_away"],
            "profil_home": data["profil_home"], "profil_away": data["profil_away"],
            "h2h": h2h, "injuries": [], "odds": {}, "poisson": data.get("poisson"),
            "style_home": classify_team_style(data["profil_home"]),
            "style_away": classify_team_style(data["profil_away"]),
            "bn": {"posterior": posterior, "outcome": outcome,
                   "signals": signals, "reliabilities": self.bn.reliability},
            "logic": {"consistent": consistent, "status": logic_status,
                      "msg": logic_message, "proof": None},
            "decision": {"market": None, "odd": None, "margin": None,
                         "expectimax": [], "chosen": None, "maximin": None,
                         "value_bets": [], "total_exposure": 0},
            "fairness": fairness,
            "learning": {"n_completed": self.learning.count_completed(),
                         "n_pending": len(self.learning.pending()),
                         "threshold": self.learning.ratio_parametres()["minimum_requis"],
                         "ratio": self.learning.ratio_parametres(),
                         "log_loss": self.learning.log_loss()},
            "diag": diagnostics, "llm_analysis": llm_analysis,
            "trace": self.trace.last(25)
        }

    def sync_completed_results(self):
        """Synchronise les prédictions en attente avec les scores API-Football.

        Les résultats ne sont enregistrés que si l'API renvoie un statut terminé
        (FT/AET/PEN) et un score valide. Une même prédiction n'est jamais
        enregistrée deux fois.
        """
        pending = self.learning.pending()
        by_date = {}
        skipped = 0
        for record in pending:
            raw_date = record.get("fixture_date") or ""
            try:
                match_date = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).date().isoformat()
            except (TypeError, ValueError):
                skipped += 1
                continue
            by_date.setdefault(match_date, set()).add(str(record.get("fixture_id")))

        result_by_id = {}
        api_errors = []
        for match_date in sorted(by_date):
            fixtures, status = self.data_agent.get_finished_fixtures(match_date)
            if status.startswith("error") or status == "skip":
                api_errors.append({"date": match_date, "status": status})
                continue
            for fixture in fixtures:
                fx = fixture.get("fixture") or {}
                fixture_id = str(fx.get("id"))
                if fixture_id not in by_date[match_date]:
                    continue
                short_status = ((fx.get("status") or {}).get("short") or "").upper()
                goals = fixture.get("goals") or {}
                home_goals, away_goals = goals.get("home"), goals.get("away")
                if short_status not in {"FT", "AET", "PEN"}:
                    continue
                if not isinstance(home_goals, int) or not isinstance(away_goals, int):
                    continue
                actual = "1" if home_goals > away_goals else ("2" if home_goals < away_goals else "N")
                result_by_id[fixture_id] = {
                    "actual": actual,
                    "score": f"{home_goals}-{away_goals}",
                    "status": short_status,
                }

        updated = []
        for record in pending:
            fixture_id = str(record.get("fixture_id"))
            result = result_by_id.get(fixture_id)
            if result and self.learning.mark_result(
                    record.get("fixture_id"), result["actual"], result):
                updated.append({"fixture_id": fixture_id, **result})

        summary = {
            "pending_before": len(pending),
            "updated": len(updated),
            "still_pending": len(self.learning.pending()),
            "skipped_invalid_date": skipped,
            "api_errors": api_errors,
            "updated_matches": updated,
        }
        self.trace.log("Learning", "synchronisation_resultats", summary, 1.0,
                       "Résultats terminés récupérés depuis API-Football.")
        return summary

    def save_trace(self):
        return self.trace.save()


def autotests():
    results = []

    def add(name, ok, detail=""):
        results.append({"test": name, "ok": bool(ok), "detail": str(detail)})

    trace = TraceManager()
    trace.log("A", "B", {"v": 1}, .8, "test")
    item = trace.last(1)[0]
    add("TraceLog champs", item["agent"] == "A" and item["confidence"] == .8, item)

    bn = BayesianNetwork()
    add("Comptage paramètres libres", bn.n_parameters() == 32, bn.n_parameters())
    posterior, probs = bn.infer({"poisson": 1, "profile": -1})
    add("Posterior normalisé", abs(sum(posterior.values()) - 1) < 1e-6, posterior)
    add("Probabilités 1N2 valides", validate_outcome_percentages(probs), probs)

    try:
        poisson = poisson_predict(1.4, 1.4, 1.4, 1.4)
        add("Masse Poisson suffisante", poisson["masse"] >= .999, poisson["masse"])
        add("Somme 1N2", abs(sum(poisson[k] for k in OUTCOMES) - 100) <= .05, poisson)
    except ValueError as exc:
        add("Poisson", False, exc)

    try:
        poisson_predict(-1, 1, 1, 1)
        add("Rejet moyenne négative", False, "Aucune exception")
    except ValueError:
        add("Rejet moyenne négative", True)

    kb = [PropLogic.clause("~a", "b"), PropLogic.clause("a")]
    entails, _ = PropLogic.entails(kb, ["b"])
    add("Résolution prouve b", entails)
    consistent, _, status = PropLogic.is_consistent(
        [PropLogic.clause("a")], ["~a"])
    add("Contradiction détectée", consistent is False and status == "inconsistent")

    fair = FairnessAudit().audit([{"actual": "1", "outcome_probs": {"1": 70, "N": 20, "2": 10}}])
    add("Audit sans groupe vide", fair["acc_outsider"] is None and fair["gap_accuracy"] is None)

    add("Seuil ratio exact", math.ceil(32 / PARAMETER_OBSERVATION_RATIO_MAX) == 320)
    return results
