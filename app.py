"""QuantFoot v14 — UI. Chargeur tolérant + affichage des tests."""
import os, sys, importlib, streamlit as st
from datetime import datetime

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

st.set_page_config(page_title="QuantFoot v14", page_icon="⚽", layout="wide")

_REQUIS = ["QuantFootAgent", "MDPSolver", "BayesianNetwork", "LearningModule",
           "PropLogic", "ExpectimaxDecision", "FairnessAudit", "TraceManager",
           "poisson_predict", "autotests", "LEARNING_MIN_SAMPLES", "MU_LIGUE"]

qf, _err = None, ""
for _nom in ("quantfoot", "quantfoot_v14", "quantfoot_v13", "quantfoot_v11"):
    try:
        _m = importlib.import_module(_nom)
    except ModuleNotFoundError:
        continue
    except Exception as e:
        _err = f"{_nom}.py : {type(e).__name__} — {e}"
        continue
    _manquants = [n for n in _REQUIS if not hasattr(_m, n)]
    if not _manquants:
        qf = _m
        break
    _err = f"{_nom}.py est une version antérieure. Manquants : {', '.join(_manquants)}"

if qf is None:
    st.error(_err or "Moteur introuvable.")
    st.info("Remplace quantfoot.py par la version v14 complète, puis redéploie "
            "quantfoot.py ET app.py dans le même commit.")
    st.code("\n".join(sorted(os.listdir(_DIR))))
    st.stop()

st.markdown("""<style>
.main-header{font-size:2.3rem;font-weight:800;color:#14563d;text-align:center;letter-spacing:-.02em}
.sub-header{font-size:1.1rem;font-weight:700;color:#22302b;margin-top:1.3rem;
margin-bottom:.6rem;border-bottom:2px solid #1f8a5c;padding-bottom:.3rem}
.success-box{background:#e2eee7;color:#123f2c;padding:.5rem;border-radius:.4rem;border-left:4px solid #1c8a5b;margin:.25rem 0}
.warning-box{background:#fbf0d9;color:#7a5210;padding:.5rem;border-radius:.4rem;border-left:4px solid #bd7212;margin:.25rem 0}
.neutral-box{background:#ece7dc;color:#4a584f;padding:.5rem;border-radius:.4rem;border-left:4px solid #8b978f;margin:.25rem 0}
.value-bet{background:#e2eee7;border:2px solid #14563d;padding:.9rem;border-radius:.5rem;margin:.4rem 0}
.trace-item{background:#f7f4ec;padding:.4rem;border-radius:.3rem;margin:.2rem 0;font-family:monospace;font-size:.78rem}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="main-header">⚽ QuantFoot v14</div>', unsafe_allow_html=True)
st.caption("BN · EM · MDP · Résolution · Expectimax · Équité — bugs v13 corrigés. "
           "Aucune performance annoncée.")

st.sidebar.header("⚙️ Configuration")


def secret(n, l):
    try:
        return st.secrets[n]
    except Exception:
        return st.sidebar.text_input(l, type="password")


api_key = (secret("API_FOOTBALL_KEY", "Clé API-Football") or "").strip()
llm_key = (secret("OPENROUTER_API_KEY", "Clé OpenRouter (optionnel)") or "").strip()
llm_model = st.sidebar.selectbox("Modèle LLM", [
    "openai/gpt-4o-mini", "anthropic/claude-3.5-haiku",
    "meta-llama/llama-3.1-8b-instruct", "qwen/qwen-2.5-72b-instruct",
    "mistralai/mistral-small"])
bankroll = st.sidebar.number_input("💰 Bankroll (FCFA)", 0, 10**8, 50000, 1000)

if not api_key:
    st.warning("🔑 Clé API-Football requise.")
    st.stop()


@st.cache_resource
def get_agent(k, lk, m):
    return qf.QuantFootAgent(k, lk, m)


agent = get_agent(api_key, llm_key, llm_model)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Quota & santé")
st.sidebar.metric("Restantes", f"{agent.data_agent.quota_remaining}/{agent.data_agent.quota_total}")
if st.sidebar.button("🩺 Tester clé API-Football", use_container_width=True):
    ok, info = agent.data_agent.status()
    (st.sidebar.success if ok else st.sidebar.error)(str(info))
if llm_key and st.sidebar.button("🔑 Tester clé OpenRouter", use_container_width=True):
    ok, msg = agent.llm_agent.verify_key()
    (st.sidebar.success if ok else st.sidebar.error)(msg)
if st.sidebar.button("🗑️ Vider le cache", use_container_width=True):
    st.sidebar.success(f"{agent.data_agent.purge_cache()} fichiers supprimés")
    st.rerun()
if st.sidebar.button("🎓 Ré-entraîner le BN (EM)", use_container_width=True):
    bn, n, meta = agent.learning.fit_em()
    if bn:
        agent.bn = bn
        st.sidebar.success(f"EM sur {n} échantillons · {meta.get('iterations')} itérations")
        st.sidebar.caption(meta.get("avertissement", ""))
    else:
        st.sidebar.warning(f"Seuil {qf.LEARNING_MIN_SAMPLES} non atteint (actuel : {n})")
st.sidebar.caption(f"μ utilisé par Poisson : {qf.MU_LIGUE} (choix, à calibrer)")
if agent.data_agent.last_errors:
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚠️ Erreurs")
    for e in agent.data_agent.last_errors[-5:]:
        st.sidebar.caption(f"• {e}")
st.sidebar.markdown("---")
selected_date = st.sidebar.date_input("📅 Date", value=datetime.today())

with st.expander("🧪 Auto-tests du moteur (à lancer avant tout usage)"):
    if st.button("Exécuter les 13 tests", type="primary"):
        rt = qf.autotests()
        ok = sum(1 for t in rt if t["ok"])
        (st.success if ok == len(rt) else st.error)(f"{ok}/{len(rt)} tests réussis")
        st.dataframe(rt, use_container_width=True, hide_index=True)
        if ok != len(rt):
            st.error("Au moins un invariant échoue : n'utilise pas le moteur pour décider.")

st.markdown("## 📋 Matchs du jour")
if st.button("🔄 Charger les matchs", type="primary"):
    with st.spinner("Chargement…"):
        st.session_state["fixtures"] = agent.data_agent.get_fixtures(
            date=selected_date.strftime("%Y-%m-%d"), timezone="Africa/Abidjan")
        st.session_state.pop("analysis", None)
        st.session_state.pop("afid", None)

fixtures = st.session_state.get("fixtures", [])
if not fixtures:
    st.info("👆 Chargez les matchs.")
    st.stop()
st.success(f"✅ {len(fixtures)} matchs")

opts = {}
for f in fixtures:
    fx = f.get("fixture") or {}
    t = f.get("teams") or {}
    lg = f.get("league") or {}
    fid = fx.get("id")
    if fid is None: continue
    opts[str(fid)] = (f"{(t.get('home') or {}).get('name','?')} vs "
                      f"{(t.get('away') or {}).get('name','?')} ({lg.get('name','?')})")
if not opts:
    st.warning("Aucun match exploitable.")
    st.stop()

sid = st.selectbox("Match", list(opts.keys()), format_func=lambda x: opts[x])
sel = next(f for f in fixtures if str((f.get("fixture") or {}).get("id")) == sid)
if st.session_state.get("afid") != sid:
    st.session_state.pop("analysis", None)
    st.session_state.pop("afid", None)
if st.button("🔬 Analyser", type="primary"):
    with st.spinner("Data → BN → Logic → Games → LLM…"):
        st.session_state["analysis"] = agent.analyze_fixture(sel, bankroll)
        st.session_state["afid"] = sid
if "analysis" not in st.session_state:
    st.info("👆 Lancez l'analyse.")
    st.stop()

a = st.session_state["analysis"]

st.markdown("## 🔍 Diagnostic sources")
cols = st.columns(4)
for i, (k, lab) in enumerate([("bilan_home", "Bilan dom"), ("bilan_away", "Bilan ext"),
                              ("profil_home", "Profil dom"), ("profil_away", "Profil ext"),
                              ("h2h", "H2H"), ("injuries", "Blessures"),
                              ("odds", "Cotes"), ("poisson", "Poisson")]):
    ic = a["diag"].get(k, "❌")
    css = "success-box" if ic == "✅" else ("neutral-box" if ic == "➖" else "warning-box")
    with cols[i % 4]:
        st.markdown(f'<div class="{css}">{ic} <b>{lab}</b></div>', unsafe_allow_html=True)

st.markdown("---")
c1, c2, c3 = st.columns([1, 3, 1])
if a.get("home_logo"): c1.image(a["home_logo"], width=90)
c2.markdown(f"### {a['home']} vs {a['away']}")
c2.markdown(f"**🏆 {a['league']}** · {str(a['date'])[:16]}")
c2.caption(f"Style dom : {a['style_home']} · Style ext : {a['style_away']}")
if a.get("away_logo"): c3.image(a["away_logo"], width=90)

st.markdown('<div class="sub-header">🧠 BN — posterior sur Strength</div>', unsafe_allow_html=True)
post = a["bn"]["posterior"]
labels = {-1: "Favori extérieur", 0: "Équilibré", 1: "Favori domicile"}
mx = max(post.values()) or 1.0
for s in sorted(post.keys()):
    st.progress(min(1.0, post[s] / mx))
    st.caption(f"{labels.get(s, s)} (S={s:+d}) : {post[s]*100:.1f} %")
o = a["bn"]["outcome"]
m1, m2, m3 = st.columns(3)
m1.metric(f"🏠 {a['home']}", f"{o['1']} %")
m2.metric("🤝 Nul", f"{o['N']} %")
m3.metric(f"✈️ {a['away']}", f"{o['2']} %")
st.caption(f"Signaux : {a['bn']['signals']} · Fiabilités : {a['bn']['reliabilities']}")
if a.get("poisson"):
    st.caption(f"Poisson — λ dom {a['poisson']['lambda_home']} / ext {a['poisson']['lambda_away']} "
               f"· μ={a['poisson']['mu_utilise']} · masse {a['poisson']['masse']}")

st.markdown('<div class="sub-header">🧩 MDP — politique π*</div>', unsafe_allow_html=True)
st.dataframe(agent.mdp.table(), use_container_width=True, hide_index=True)
st.caption(f"Value iteration : {agent.mdp.iterations_faites} itérations. "
           "Récompenses = choix de conception, non mesurées.")
if agent.data_agent.mdp_decisions:
    with st.expander("Dernières décisions de cache"):
        st.dataframe(agent.data_agent.mdp_decisions[-15:], use_container_width=True, hide_index=True)

st.markdown('<div class="sub-header">🧮 Logic — résolution</div>', unsafe_allow_html=True)
lg = a["logic"]
st.markdown(f'<div class="{"success-box" if lg["consistent"] else "warning-box"}">'
            f'{"✅" if lg["consistent"] else "❌"} {lg["msg"]}</div>', unsafe_allow_html=True)
if lg.get("proof"):
    st.caption(f"Preuve par réfutation : stake_pos ⊨ prob_gt_implied → {lg['proof']}")

st.markdown('<div class="sub-header">🎮 Games — expectimax vs maximin</div>', unsafe_allow_html=True)
dec = a["decision"]
if dec["expectimax"]:
    st.dataframe(dec["expectimax"], use_container_width=True, hide_index=True)
    if dec.get("chosen") and dec.get("maximin"):
        st.caption(f"Expectimax (utilité log) : fraction {dec['chosen']['fraction']} · "
                   f"Maximin (pire-cas) : fraction {dec['maximin']['fraction']} · "
                   f"plafond {qf.ExpectimaxDecision.PLAFOND_PCT*100:.0f} % de la bankroll")
if dec["value_bets"]:
    b = dec["value_bets"][0]
    st.markdown(f"""<div class="value-bet"><h3>{b['outcome']} — cote {b['odd']}</h3>
<ul><li>Modèle {b['model_prob']} % vs implicite {b['implied_prob']} % (edge {b['edge']:+} pts)</li>
<li>EV = {b['ev']} · mise expectimax <b>{b['stake']:,.0f} FCFA</b> · {b['recommendation']}</li></ul></div>""",
                unsafe_allow_html=True)
else:
    st.info("ℹ️ Aucune mise autorisée par le moteur.")
if dec.get("margin") is not None:
    st.caption(f"Marge bookmaker : {dec['margin']} %")

st.markdown('<div class="sub-header">⚖️ Society — équité</div>', unsafe_allow_html=True)
f = a["fairness"]
af = f"{f['acc_favori']:.2f}" if f["acc_favori"] is not None else "—"
au = f"{f['acc_outsider']:.2f}" if f["acc_outsider"] is not None else "—"
gp = f"{f['gap']:.3f}" if f["gap"] is not None else "—"
st.caption(f"Accuracy favori {af} (n={f['n_favori']}) · outsider {au} (n={f['n_outsider']}) · gap {gp}")
if not f["interpretable"]:
    st.caption("Effectifs insuffisants dans un groupe : écart non interprétable.")
elif f["alerte_biais"]:
    st.warning("⚠️ Écart de calibration entre favoris et outsiders.")

st.markdown('<div class="sub-header">📚 Learning — EM</div>', unsafe_allow_html=True)
L = a["learning"]
rt = L["ratio"]
st.caption(f"{L['n_completed']}/{L['threshold']} résultats · "
           f"{rt['n_parametres']} paramètres · ratio {rt['ratio']} param/observation")
if not rt["suffisant"]:
    st.warning(f"EM bloqué : {rt['n_parametres']} paramètres pour {rt['n_echantillons']} observations. "
               f"Seuil {L['threshold']}.")
if L.get("log_loss"):
    ll = L["log_loss"]
    st.caption(f"Log-loss observé {ll['log_loss']} (n={ll['n']}) · "
               f"baseline uniforme {ll['baseline_uniforme']}. "
               "Le modèle n'est utile que s'il est inférieur — et battre le hasard "
               "ne suffit pas à battre le bookmaker.")
pend = agent.learning.pending()
if pend:
    po = {str(p["fixture_id"]): f"#{p['fixture_id']} · {p['timestamp'][:16]}" for p in pend[-30:]}
    fs = st.selectbox("Prédiction en attente", list(po.keys()), format_func=lambda x: po[x])
    act = st.radio("Résultat réel", ["1", "N", "2"], horizontal=True)
    if st.button("Enregistrer le résultat"):
        if agent.learning.mark_result(int(fs), act):
            st.success("Enregistré.")
            st.rerun()

st.markdown('<div class="sub-header">🤖 Synthèse LLM</div>', unsafe_allow_html=True)
st.markdown(a["llm_analysis"])

with st.expander("🔍 Traçabilité"):
    for t in reversed(a["trace"]):
        st.markdown(f'<div class="trace-item"><b>[{t["agent"]}]</b> {t["action"]} '
                    f'(conf {t["confidence"]:.2f}) — {t["reasoning"]}</div>', unsafe_allow_html=True)
    if st.button("💾 Exporter la trace"):
        st.success(str(agent.save_trace()))

st.markdown("---")
st.caption(f"QuantFoot v14 · quota {agent.data_agent.quota_remaining}/{agent.data_agent.quota_total}")