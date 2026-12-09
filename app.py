"""
QuantFoot v11 — Interface Streamlit
Lancement local : streamlit run app.py
"""
import os
import sys
import streamlit as st
from datetime import datetime

# ── Import tolérant (fix Streamlit Cloud) : accepte quantfoot_v11.py OU quantfoot.py ──
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

qf = None
_import_err = ""
for _mod in ("quantfoot_v11", "quantfoot"):
    try:
        _m = __import__(_mod)
        if hasattr(_m, "QuantFootAgent") and hasattr(_m, "LearningModule"):
            qf = _m
            break
        _import_err = f"{_mod}.py trouvé mais ANCIENNE version (QuantFootAgent absent)."
    except ModuleNotFoundError:
        continue
    except Exception as e:
        _import_err = f"{_mod}.py : {e}"

if qf is None:
    st.set_page_config(page_title="QuantFoot — Erreur", page_icon="⚠️")
    st.error(_import_err or "Moteur QuantFoot introuvable.")
    st.code("Fichiers présents :\n" + "\n".join(sorted(os.listdir(_APP_DIR))))
    st.info("Collez le moteur v11 dans `quantfoot.py` (ou créez `quantfoot_v11.py`), "
            "puis committez et Reboot.")
    st.stop()

st.set_page_config(page_title="QuantFoot v11", page_icon="⚽", layout="wide")

st.markdown("""
<style>
.main-header{font-size:2.4rem;font-weight:bold;color:#1f77b4;text-align:center;margin-bottom:.4rem}
.sub-header{font-size:1.25rem;font-weight:600;color:#2c3e50;margin-top:1.4rem;margin-bottom:.7rem;
border-bottom:2px solid #3498db;padding-bottom:.3rem}
.success-box{background:#d4edda;color:#155724;padding:.5rem;border-radius:.4rem;
border-left:4px solid #28a745;margin:.25rem 0}
.warning-box{background:#fff3cd;color:#856404;padding:.5rem;border-radius:.4rem;
border-left:4px solid #ffc107;margin:.25rem 0}
.profile-card{background:#e7f3ff;padding:.9rem;border-radius:.4rem;margin:.4rem 0}
.value-bet{background:#d1ecf1;border:2px solid #0c5460;padding:.9rem;border-radius:.4rem;margin:.4rem 0}
.trace-item{background:#f8f9fa;padding:.4rem;border-radius:.3rem;margin:.2rem 0;
font-family:monospace;font-size:.8rem}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">⚽ QuantFoot v11</div>', unsafe_allow_html=True)
st.markdown("*Architecture agentique CS221 : BN + Learning + Games + Logic + MDP + LLM + Society*")


# ── Sidebar configuration ──
st.sidebar.header("⚙️ Configuration")


def get_secret_or_input(name, label):
    try:
        return st.secrets[name]
    except Exception:
        return st.sidebar.text_input(label, type="password")


api_key = get_secret_or_input("API_FOOTBALL_KEY", "Clé API-Football")
llm_key = get_secret_or_input("OPENROUTER_API_KEY", "Clé OpenRouter (optionnel)")

LLM_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku",
              "meta-llama/llama-3.1-8b-instruct", "qwen/qwen-2.5-72b-instruct",
              "mistralai/mistral-small"]
llm_model = st.sidebar.selectbox("Modèle LLM", LLM_MODELS)
bankroll = st.sidebar.number_input("💰 Bankroll (FCFA)", 0, 10**8, 50000, 1000)

if not api_key:
    st.warning("🔑 Entrez votre clé API-Football dans la barre latérale")
    st.stop()


@st.cache_resource
def get_agent(key, lkey, model):
    return qf.QuantFootAgent(key, lkey, model)


agent = get_agent(api_key, llm_key, llm_model)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Quota & santé")
st.sidebar.metric("Restantes", f"{agent.data_agent.quota_remaining}/{agent.data_agent.quota_total}")
if st.sidebar.button("🩺 Tester la clé API", use_container_width=True):
    ok, info = agent.data_agent.status()
    if ok:
        st.sidebar.success(f"Plan {info['plan']} · {info['used']}/{info['limit_day']} · actif={info['active']}")
    else:
        st.sidebar.error(str(info.get("error")))

if st.sidebar.button("🗑️ Vider le cache", use_container_width=True):
    n = agent.data_agent.purge_cache()
    st.sidebar.success(f"{n} fichiers supprimés")
    st.rerun()

if agent.data_agent.last_errors:
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚠️ Dernières erreurs")
    for e in agent.data_agent.last_errors[-5:]:
        st.sidebar.caption(f"• {e}")

st.sidebar.markdown("---")
selected_date = st.sidebar.date_input("📅 Date des matchs", value=datetime.today())


# ── Chargement des matchs ──
st.markdown("## 📋 Matchs du jour")
if st.button("🔄 Charger les matchs", type="primary"):
    with st.spinner("Chargement..."):
        st.session_state["fixtures"] = agent.data_agent.get_fixtures(
            date=selected_date.strftime("%Y-%m-%d"), timezone="Africa/Abidjan")
        st.session_state.pop("analysis", None)
        st.session_state.pop("analysis_fixture_id", None)

fixtures = st.session_state.get("fixtures", [])
if not fixtures:
    st.info("👆 Cliquez sur 'Charger les matchs'")
    st.stop()
st.success(f"✅ {len(fixtures)} matchs chargés")

options = {str(f["fixture"]["id"]):
           f"{f['teams']['home']['name']} vs {f['teams']['away']['name']} ({f['league']['name']})"
           for f in fixtures}
selected_id = st.selectbox("Match à analyser", list(options.keys()),
                           format_func=lambda x: options[x])
selected_fixture = next(f for f in fixtures if str(f["fixture"]["id"]) == selected_id)

if st.session_state.get("analysis_fixture_id") != selected_id:
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_fixture_id", None)

if st.button("🔬 Lancer l'analyse agentique", type="primary"):
    with st.spinner("Pipeline : Data → Model(BN) → Decision(Games) → LLM..."):
        st.session_state["analysis"] = agent.analyze_fixture(selected_fixture, bankroll)
        st.session_state["analysis_fixture_id"] = selected_id

if "analysis" not in st.session_state:
    st.info("👆 Cliquez sur 'Lancer l'analyse agentique'")
    st.stop()

a = st.session_state["analysis"]


# ── Diagnostic des sources ──
st.markdown("## 🔍 Diagnostic des sources")
cols = st.columns(4)
for i, (k, label) in enumerate([("bilan_home", "Bilan dom"), ("bilan_away", "Bilan ext"),
                                ("profil_home", "Profil dom"), ("profil_away", "Profil ext"),
                                ("h2h", "H2H"), ("injuries", "Blessures"),
                                ("odds", "Cotes"), ("poisson", "Poisson")]):
    icon = a["diag"].get(k, "⏳")
    with cols[i % 4]:
        st.markdown(f'<div class="{"success-box" if icon == "✅" else "warning-box"}">'
                    f'{icon} <b>{label}</b></div>', unsafe_allow_html=True)


# ── En-tête match ──
st.markdown("---")
c1, c2, c3 = st.columns([1, 3, 1])
if a["home_logo"]:
    c1.image(a["home_logo"], width=100)
c2.markdown(f"### {a['home']} vs {a['away']}")
c2.markdown(f"**🏆 {a['league']}** · Saison {a['season']} · {a['date'][:16]}")
if a["away_logo"]:
    c3.image(a["away_logo"], width=100)


# ── BN ──
st.markdown('<div class="sub-header">🧠 Fusion bayésienne (BN)</div>', unsafe_allow_html=True)
probs = a["model"]["probabilities"]
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"🏠 {a['home']}", f"{probs['1']}%")
m2.metric("🤝 Nul", f"{probs['N']}%")
m3.metric(f"✈️ {a['away']}", f"{probs['2']}%")
m4.metric("Confiance", f"{a['model']['confidence']:.2f}")
st.caption(f"Poids BN : {agent.model_agent.bn.weights}")
if a["decision"].get("margin") is not None:
    st.caption(f"Marge bookmaker (non-arbitrage) : {a['decision']['margin']}%")


# ── Bilans ──
st.markdown('<div class="sub-header">📈 Bilans de saison</div>', unsafe_allow_html=True)
ch, ca = st.columns(2)


def render_bilan(col, name, b):
    with col:
        st.markdown(f"#### {name}")
        if not b:
            st.warning("Indisponible")
            return
        st.markdown(f"- **Matchs** : {b['matches_played']} · **V/N/D** : "
                    f"{b['wins']}/{b['draws']}/{b['losses']}\n"
                    f"- **Buts/match** : {b['goals_for_avg']:.2f} pour / "
                    f"{b['goals_against_avg']:.2f} contre\n"
                    f"- **Clean sheets** : {b['clean_sheets']} · **Sans marquer** : {b['failed_to_score']}\n"
                    f"- **Forme** : `{b['form'][-10:]}`")


render_bilan(ch, a["home"], a["bilan_home"])
render_bilan(ca, a["away"], a["bilan_away"])


# ── Profils ──
st.markdown('<div class="sub-header">🎨 Profils stylistiques (3 derniers matchs)</div>', unsafe_allow_html=True)
ch, ca = st.columns(2)


def render_profile(col, name, p):
    with col:
        st.markdown(f"#### {name}")
        if not p:
            st.warning("Indisponible")
            return
        st.info(f"**Style** : {qf.classify_team_style(p)}")
        st.markdown(f'<div class="profile-card">Possession {p.get("possession_avg", "?")}% · '
                    f'Tirs {p.get("shots_avg", "?")} (cadrés {p.get("shots_on_target_avg", "?")}) · '
                    f'Corners {p.get("corners_avg", "?")} · Fautes {p.get("fouls_avg", "?")} · '
                    f'sur {p.get("n_matches_analyzed", "?")} match(s)</div>', unsafe_allow_html=True)


render_profile(ch, a["home"], a["profil_home"])
render_profile(ca, a["away"], a["profil_away"])


# ── H2H ──
if a["h2h"]:
    st.markdown('<div class="sub-header">🥊 Face-à-face</div>', unsafe_allow_html=True)
    for h in a["h2h"][:5]:
        g = h.get("goals") or {}
        t = h.get("teams") or {}
        st.markdown(f"**{(h.get('fixture', {}).get('date') or '')[:10]}** — "
                    f"{(t.get('home') or {}).get('name', '?')} "
                    f"**{g.get('home', '?')}-{g.get('away', '?')}** "
                    f"{(t.get('away') or {}).get('name', '?')}")


# ── Blessures ──
if a["injuries"]:
    st.markdown('<div class="sub-header">🏥 Blessures</div>', unsafe_allow_html=True)
    by_team = {}
    for i in a["injuries"]:
        by_team.setdefault((i.get("team") or {}).get("name", "?"), []).append(i)
    for team, lst in by_team.items():
        st.markdown(f"**{team}** : " + ", ".join(
            f"{(x.get('player') or {}).get('name', '?')} ({x.get('reason', '?')})" for x in lst[:6]))


# ── Value bets ──
st.markdown('<div class="sub-header">🎯 Value Bets (Games : EV + Kelly + exposition)</div>', unsafe_allow_html=True)
if a["decision"]["value_bets"]:
    labels = {"1": a["home"], "N": "Nul", "2": a["away"]}
    for b in a["decision"]["value_bets"]:
        st.markdown(f"""<div class="value-bet"><h3>{labels[b['outcome']]} — cote {b['odd']}</h3>
<ul><li>Modèle {b['model_prob']}% vs implicite {b['implied_prob']}% (edge +{b['edge']}%)</li>
<li>EV = {b['ev']}</li><li>Mise Kelly fractionnaire : <b>{b['stake']:,.0f} FCFA</b></li>
<li>{b['recommendation']}</li></ul></div>""", unsafe_allow_html=True)
    st.caption(f"Exposition totale : {a['decision']['total_exposure']:,.0f} FCFA "
               f"(plafond 10% bankroll)")
else:
    st.info("ℹ️ Aucun value bet (EV ≤ 0 partout). Le moteur refuse de miser : comportement attendu.")


# ── LLM ──
st.markdown('<div class="sub-header">🤖 Synthèse LLM (prompt adaptatif)</div>', unsafe_allow_html=True)
st.markdown(a["llm_analysis"])


# ── Traçabilité (Society) ──
with st.expander("🔍 Traçabilité des agents (Society)"):
    for t in reversed(a["trace"]):
        st.markdown(f'<div class="trace-item"><b>[{t["agent"]}]</b> {t["action"]} '
                    f'(conf {t["confidence"]:.2f}) — {t["reasoning"]}</div>', unsafe_allow_html=True)
    if st.button("💾 Exporter la trace JSON"):
        p = agent.save_trace()
        st.success(f"Trace exportée : {p}")


# ── Apprentissage (Learning) ──
with st.expander("📚 Apprentissage (CS221 Learning)"):
    st.caption("Enregistrez le résultat réel des matchs analysés pour ré-entraîner les poids du BN.")
    pending = agent.learning.pending()
    if pending:
        opts = {str(p["fixture_id"]): f"#{p['fixture_id']} ({p['timestamp'][:16]})" for p in pending[-20:]}
        fid_sel = st.selectbox("Prédiction en attente", list(opts.keys()),
                               format_func=lambda x: opts[x])
        actual = st.radio("Résultat réel", ["1", "N", "2"], horizontal=True)
        if st.button("Enregistrer le résultat"):
            if agent.learning.mark_result(int(fid_sel), actual):
                st.success("Résultat enregistré.")
                st.rerun()
    else:
        st.info("Aucune prédiction en attente.")
    if st.button("🔄 Ré-entraîner les poids du BN"):
        w = agent.learning.update_weights()
        st.session_state.pop("analysis", None)
        st.success(f"Nouveaux poids : {w}")
        st.rerun()

st.markdown("---")
st.caption(f"QuantFoot v11 · Quota {agent.data_agent.quota_remaining}/"
           f"{agent.data_agent.quota_total} · Poids BN {agent.model_agent.bn.weights}")