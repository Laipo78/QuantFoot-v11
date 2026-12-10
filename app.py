"""QuantFoot v13 — UI affichant les vrais algorithmes CS221."""
import os, sys, streamlit as st
from datetime import datetime

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path: sys.path.insert(0, _APP_DIR)

qf = None; _err = ""
for _m in ("quantfoot_v11", "quantfoot"):
    try:
        mod = __import__(_m)
        if hasattr(mod, "QuantFootAgent") and hasattr(mod, "MDPSolver"):
            qf = mod; break
        _err = f"{_m}.py = ANCIENNE version (MDPSolver absent)."
    except ModuleNotFoundError: continue
    except Exception as e: _err = f"{_m}.py: {e}"
if qf is None:
    st.set_page_config(page_title="Erreur", page_icon="⚠️")
    st.error(_err or "Moteur introuvable.")
    st.code("\n".join(sorted(os.listdir(_APP_DIR))))
    st.stop()

st.set_page_config(page_title="QuantFoot v13", page_icon="⚽", layout="wide")
st.markdown("""<style>
.main-header{font-size:2.4rem;font-weight:bold;color:#1f77b4;text-align:center}
.sub-header{font-size:1.2rem;font-weight:600;color:#2c3e50;margin-top:1.3rem;margin-bottom:.6rem;border-bottom:2px solid #3498db;padding-bottom:.3rem}
.success-box{background:#d4edda;color:#155724;padding:.5rem;border-radius:.4rem;border-left:4px solid #28a745;margin:.25rem 0}
.warning-box{background:#fff3cd;color:#856404;padding:.5rem;border-radius:.4rem;border-left:4px solid #ffc107;margin:.25rem 0}
.neutral-box{background:#e2e3e5;color:#383d41;padding:.5rem;border-radius:.4rem;border-left:4px solid #6c757d;margin:.25rem 0}
.value-bet{background:#d1ecf1;border:2px solid #0c5460;padding:.9rem;border-radius:.4rem;margin:.4rem 0}
.trace-item{background:#f8f9fa;padding:.4rem;border-radius:.3rem;margin:.2rem 0;font-family:monospace;font-size:.8rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="main-header">⚽ QuantFoot v13</div>', unsafe_allow_html=True)
st.markdown("*BN (élimination de variables) · Learning (EM) · MDP (value iteration) · Logic (résolution) · Games (expectimax) · Society (équité)*")

st.sidebar.header("⚙️ Configuration")
def get_secret_or_input(n, l):
    try: return st.secrets[n]
    except Exception: return st.sidebar.text_input(l, type="password")
api_key = (get_secret_or_input("API_FOOTBALL_KEY", "Clé API-Football") or "").strip()
llm_key = (get_secret_or_input("OPENROUTER_API_KEY", "Clé OpenRouter (optionnel)") or "").strip()
llm_model = st.sidebar.selectbox("Modèle LLM", ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku",
                                                "meta-llama/llama-3.1-8b-instruct", "qwen/qwen-2.5-72b-instruct",
                                                "mistralai/mistral-small"])
bankroll = st.sidebar.number_input("💰 Bankroll (FCFA)", 0, 10**8, 50000, 1000)
if not api_key:
    st.warning("🔑 Clé API-Football requise"); st.stop()

@st.cache_resource
def get_agent(k, lk, m): return qf.QuantFootAgent(k, lk, m)
agent = get_agent(api_key, llm_key, llm_model)

st.sidebar.markdown("---"); st.sidebar.subheader("📊 Quota & santé")
st.sidebar.metric("Restantes", f"{agent.data_agent.quota_remaining}/{agent.data_agent.quota_total}")
if st.sidebar.button("🩺 Tester clé API-Football", use_container_width=True):
    ok, info = agent.data_agent.status()
    (st.sidebar.success if ok else st.sidebar.error)(str(info))
if llm_key and st.sidebar.button("🔑 Tester clé OpenRouter", use_container_width=True):
    ok, msg = agent.llm_agent.verify_key()
    (st.sidebar.success if ok else st.sidebar.error)(msg)
if st.sidebar.button("🗑️ Vider le cache", use_container_width=True):
    st.sidebar.success(f"{agent.data_agent.purge_cache()} fichiers supprimés"); st.rerun()
if st.sidebar.button("🎓 Ré-entraîner le BN (EM)", use_container_width=True):
    bn, n = agent.learning.fit_em()
    if bn:
        agent.bn = bn; st.sidebar.success(f"EM convergé sur {n} échantillons")
    else:
        st.sidebar.warning(f"Il faut ≥{qf.LEARNING_MIN_SAMPLES} résultats (actuel: {n})")
    st.rerun()
if agent.data_agent.last_errors:
    st.sidebar.markdown("---"); st.sidebar.subheader("⚠️ Erreurs")
    for e in agent.data_agent.last_errors[-5:]: st.sidebar.caption(f"• {e}")

st.sidebar.markdown("---")
selected_date = st.sidebar.date_input("📅 Date", value=datetime.today())

st.markdown("## 📋 Matchs du jour")
if st.button("🔄 Charger les matchs", type="primary"):
    with st.spinner("Chargement..."):
        st.session_state["fixtures"] = agent.data_agent.get_fixtures(
            date=selected_date.strftime("%Y-%m-%d"), timezone="Africa/Abidjan")
        st.session_state.pop("analysis", None); st.session_state.pop("afid", None)
fixtures = st.session_state.get("fixtures", [])
if not fixtures: st.info("👆 Chargez les matchs"); st.stop()
st.success(f"✅ {len(fixtures)} matchs")

opts = {str(f["fixture"]["id"]): f"{f['teams']['home']['name']} vs {f['teams']['away']['name']} ({f['league']['name']})" for f in fixtures}
sid = st.selectbox("Match", list(opts.keys()), format_func=lambda x: opts[x])
sel = next(f for f in fixtures if str(f["fixture"]["id"]) == sid)
if st.session_state.get("afid") != sid:
    st.session_state.pop("analysis", None); st.session_state.pop("afid", None)
if st.button("🔬 Analyser (pipeline CS221)", type="primary"):
    with st.spinner("Data → BN(inférence) → Logic(résolution) → Games(expectimax) → LLM..."):
        st.session_state["analysis"] = agent.analyze_fixture(sel, bankroll)
        st.session_state["afid"] = sid
if "analysis" not in st.session_state: st.info("👆 Lancez l'analyse"); st.stop()
a = st.session_state["analysis"]

st.markdown("## 🔍 Diagnostic sources")
cols = st.columns(4)
for i, (k, lab) in enumerate([("bilan_home","Bilan dom"),("bilan_away","Bilan ext"),("profil_home","Profil dom"),
                              ("profil_away","Profil ext"),("h2h","H2H"),("injuries","Blessures"),
                              ("odds","Cotes"),("poisson","Poisson")]):
    ic = a["diag"].get(k, "⏳")
    with cols[i % 4]:
        css = "success-box" if ic == "✅" else ("neutral-box" if ic == "➖" else "warning-box")
        st.markdown(f'<div class="{css}">{ic} <b>{lab}</b></div>', unsafe_allow_html=True)

st.markdown("---")
c1, c2, c3 = st.columns([1, 3, 1])
if a["home_logo"]: c1.image(a["home_logo"], width=100)
c2.markdown(f"### {a['home']} vs {a['away']}")
c2.markdown(f"**🏆 {a['league']}** · {a['date'][:16]}")
if a["away_logo"]: c3.image(a["away_logo"], width=100)

st.markdown('<div class="sub-header">🧠 BN — Posterior sur Strength (élimination de variables)</div>', unsafe_allow_html=True)
post = a["bn"]["posterior"]
labels = {-2: "Très fav ext", -1: "Fav ext", 0: "Égal", 1: "Fav dom", 2: "Très fav dom"}
for s in [-2, -1, 0, 1, 2]:
    st.progress(post[s] / max(post.values()) if max(post.values()) else 0)
    st.caption(f"{labels[s]} (S={s:+d}) : {post[s]*100:.1f}%")
o = a["bn"]["outcome"]
m1, m2, m3 = st.columns(3)
m1.metric(f"🏠 {a['home']}", f"{o['1']}%"); m2.metric("🤝 Nul", f"{o['N']}%"); m3.metric(f"✈️ {a['away']}", f"{o['2']}%")
st.caption(f"Signaux capteurs : {a['bn']['signals']} · Fiabilités apprises (EM) : {a['bn']['reliabilities']}")

st.markdown('<div class="sub-header">🧩 MDP — Politique π* (value iteration)</div>', unsafe_allow_html=True)
st.caption(f"Dernière décision de cache: voir trace (action choisie par π*). "
           f"Table π*: {agent.mdp.policy}")

st.markdown('<div class="sub-header">🧮 Logic — Résolution propositionnelle</div>', unsafe_allow_html=True)
lg = a["logic"]
st.markdown(f'<div class="{"success-box" if lg["consistent"] else "warning-box"}">'
            f'{"✅" if lg["consistent"] else "❌"} {lg["msg"]}</div>', unsafe_allow_html=True)
if lg["proof"]: st.caption(f"Preuve par réfutation : stake_pos ⊨ prob_gt_implied → {lg['proof']}")

st.markdown('<div class="sub-header">🎮 Games — Expectimax vs Maximin</div>', unsafe_allow_html=True)
dec = a["decision"]
if dec["expectimax"]:
    st.dataframe(dec["expectimax"], use_container_width=True, hide_index=True)
    st.caption(f"Choix expectimax (utilité log): fraction {dec['chosen']['fraction']} · "
               f"Choix maximin (pire-cas): fraction {dec['maximin']['fraction']}")
if dec["value_bets"]:
    b = dec["value_bets"][0]
    st.markdown(f"""<div class="value-bet"><h3>{b['outcome']} — cote {b['odd']}</h3>
<ul><li>Modèle {b['model_prob']}% vs implicite {b['implied_prob']}% (edge +{b['edge']}%)</li>
<li>EV={b['ev']} · Mise expectimax <b>{b['stake']:,.0f} FCFA</b> · {b['recommendation']}</li></ul></div>""", unsafe_allow_html=True)
else:
    st.info("ℹ️ Aucun value bet (EV ≤ 0).")
if dec["margin"] is not None: st.caption(f"Marge bookmaker: {dec['margin']}%")

st.markdown('<div class="sub-header">⚖️ Society — Audit d\'équité</div>', unsafe_allow_html=True)
f = a["fairness"]
if f["acc_favori"] is not None:
    st.caption(f"Accuracy favori {f['acc_favori']:.2f} (n={f['n_favori']}) vs outsider {f['acc_outsider']:.2f} (n={f['n_outsider']}) · gap={f['gap']}")
    if f["alerte_biais"]: st.warning("⚠️ Biais de calibration détecté entre favoris et outsiders.")
else:
    st.caption("Pas encore assez de résultats enregistrés pour auditer l'équité.")

st.markdown('<div class="sub-header">📚 Learning — EM</div>', unsafe_allow_html=True)
L = a["learning"]
st.caption(f"{L['n_completed']}/{L['threshold']} résultats enregistrés. "
           f"Bouton sidebar 'Ré-entraîner le BN (EM)' actif dès le seuil.")
pend = agent.learning.pending()
if pend:
    po = {str(p["fixture_id"]): f"#{p['fixture_id']}" for p in pend[-20:]}
    fs = st.selectbox("Prédiction en attente", list(po.keys()), format_func=lambda x: po[x])
    act = st.radio("Résultat réel", ["1", "N", "2"], horizontal=True)
    if st.button("Enregistrer résultat"):
        if agent.learning.mark_result(int(fs), act): st.success("Enregistré."); st.rerun()

st.markdown('<div class="sub-header">🤖 Synthèse LLM</div>', unsafe_allow_html=True)
st.markdown(a["llm_analysis"])

with st.expander("🔍 Traçabilité (Society)"):
    for t in reversed(a["trace"]):
        st.markdown(f'<div class="trace-item"><b>[{t["agent"]}]</b> {t["action"]} (conf {t["confidence"]:.2f}) — {t["reasoning"]}</div>', unsafe_allow_html=True)
    if st.button("💾 Exporter trace"): st.success(f"{agent.save_trace()}")

st.markdown("---")
st.caption(f"QuantFoot v13 · Quota {agent.data_agent.quota_remaining}/{agent.data_agent.quota_total}")