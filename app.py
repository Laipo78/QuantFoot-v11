"""Interface Streamlit de QuantFoot — analyse statistique, sans recommandations de mises."""
import os
import sys
import importlib
from datetime import date

import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

st.set_page_config(page_title="QuantFoot", page_icon="⚽", layout="wide")

try:
    import quantfoot as qf
except Exception as exc:
    st.error(f"Impossible de charger quantfoot.py : {type(exc).__name__} — {exc}")
    st.stop()

st.markdown("""
<style>
.main-title {font-size:2.2rem;font-weight:800;text-align:center;color:#176044}
.section-title {font-size:1.15rem;font-weight:700;border-bottom:2px solid #23845d;padding-bottom:.35rem}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">⚽ QuantFoot</div>', unsafe_allow_html=True)
st.caption("Analyse statistique du football · réseau bayésien · Poisson · historique · traçabilité")
st.info("Outil d'analyse et d'apprentissage. Les probabilités sont des estimations de modèle, pas des certitudes. Aucune recommandation de pari ou de mise.")

st.sidebar.header("Configuration")


def read_secret(name, label):
    """Retourne la clé des secrets, sinon affiche TOUJOURS un champ de saisie."""
    valeur = ""
    try:
        valeur = str(st.secrets.get(name, "") or "").strip()
    except Exception:
        valeur = ""
    if valeur:
        return valeur
    return st.sidebar.text_input(label, type="password", key=f"saisie_{name}")


with st.sidebar.expander("Où mettre les clés"):
    st.markdown(
        "**Streamlit Cloud** (permanent) : Manage app → Settings → Secrets, coller :\n\n"
        "```\nAPI_FOOTBALL_KEY = \"ta_cle\"\nOPENROUTER_API_KEY = \"ta_cle\"\n```\n\n"
        "**Champ ci-dessous** (temporaire) : valable pour cette session seulement."
    )

api_key = (read_secret("API_FOOTBALL_KEY", "Clé API-Football") or "").strip()
llm_key = (read_secret("OPENROUTER_API_KEY", "Clé OpenRouter (facultative)") or "").strip()
llm_model = st.sidebar.selectbox("Modèle de synthèse", [
    "openai/gpt-4o-mini", "anthropic/claude-3.5-haiku",
    "meta-llama/llama-3.1-8b-instruct", "qwen/qwen-2.5-72b-instruct"
])
selected_date = st.sidebar.date_input("Date des matchs", value=date.today())

if not api_key:
    st.warning("Ajoute ta clé API-Football dans les secrets Streamlit ou dans la barre latérale.")
    st.stop()

@st.cache_resource
def get_agent(api, llm, model):
    return qf.QuantFootAgent(api, llm, model)

agent = get_agent(api_key, llm_key, llm_model)

st.markdown("## Synchronisation des résultats et apprentissage")
st.caption("Les scores terminés sont récupérés depuis API-Football et associés aux prédictions déjà enregistrées.")
auto_sync = st.checkbox("Vérifier automatiquement les résultats à chaque actualisation", value=True)
if auto_sync:
    # L'API est mise en cache 5 minutes pour limiter les appels répétés.
    auto_report = agent.sync_completed_results()
    if auto_report["updated"]:
        st.success(f"Synchronisation automatique : {auto_report['updated']} résultat(s) ajouté(s).")
        ratio_now = agent.learning.ratio_parametres()
        if ratio_now["suffisant"]:
            fitted, n_fitted, metadata = agent.learning.fit_em()
            if fitted is not None:
                agent.bn = fitted
                st.success(f"Modèle réentraîné automatiquement sur {n_fitted} résultats.")
                st.session_state["last_training"] = metadata
if st.button("Synchroniser maintenant", type="primary"):
    with st.spinner("Récupération des scores terminés depuis API-Football..."):
        sync_report = agent.sync_completed_results()
    st.session_state["last_sync_report"] = sync_report
    st.success(f"{sync_report['updated']} résultat(s) ajouté(s) à l'historique.")
    if sync_report["updated"]:
        ratio_now = agent.learning.ratio_parametres()
        if ratio_now["suffisant"]:
            fitted, n_fitted, metadata = agent.learning.fit_em()
            if fitted is not None:
                agent.bn = fitted
                st.success(f"Modèle réentraîné sur {n_fitted} résultats.")
                st.session_state["last_training"] = metadata
    if sync_report["api_errors"]:
        st.warning(f"Certaines dates n'ont pas pu être interrogées : {sync_report['api_errors']}")
    if sync_report["updated_matches"]:
        st.dataframe(sync_report["updated_matches"], use_container_width=True, hide_index=True)
last_training = st.session_state.get("last_training")
if last_training:
    st.caption("Dernier entraînement : " + str(last_training.get("iterations", "—")) + " itérations EM.")

with st.sidebar:
    st.subheader("État des sources")
    if st.button("Tester la connexion API", use_container_width=True):
        ok, info = agent.data_agent.status()
        st.success(info) if ok else st.error(info)
    if st.button("Vider le cache", use_container_width=True):
        st.success(f"{agent.data_agent.purge_cache()} fichiers supprimés")
        st.rerun()
    if st.button("Lancer les auto-tests", use_container_width=True):
        tests = qf.autotests()
        passed = sum(t["ok"] for t in tests)
        st.write(f"{passed}/{len(tests)} tests réussis")
        st.dataframe(tests, use_container_width=True, hide_index=True)
    if st.button("Réentraîner le modèle EM", use_container_width=True):
        fitted, n, metadata = agent.learning.fit_em()
        if fitted:
            agent.bn = fitted
            st.success(f"EM terminé sur {n} observations.")
            st.json(metadata)
        else:
            st.warning(metadata.get("motif", f"Entraînement impossible ({n} observations)."))
    st.caption(f"Paramètres libres du BN : {agent.bn.n_parameters()}")
    st.caption("Les données de saison non datées sont exclues des analyses historiques.")

st.markdown("## Matchs")
if st.button("Charger les matchs", type="primary"):
    with st.spinner("Chargement des rencontres..."):
        st.session_state["fixtures"] = agent.data_agent.get_fixtures(
            date=selected_date.strftime("%Y-%m-%d"), timezone="Africa/Abidjan")
        st.session_state.pop("analysis", None)

fixtures = st.session_state.get("fixtures", [])
if not fixtures:
    st.info("Charge les matchs de la date sélectionnée.")
    st.stop()

options = {}
for fixture in fixtures:
    fx = fixture.get("fixture") or {}
    teams = fixture.get("teams") or {}
    league = fixture.get("league") or {}
    if fx.get("id") is not None:
        options[str(fx["id"])] = (
            f"{(teams.get('home') or {}).get('name', '?')} vs "
            f"{(teams.get('away') or {}).get('name', '?')} — "
            f"{league.get('name', '?')}"
        )

if not options:
    st.warning("Aucun match exploitable dans la réponse de l'API.")
    st.stop()

fixture_id = st.selectbox("Sélectionner un match", list(options), format_func=lambda x: options[x])
selected_fixture = next(
    f for f in fixtures if str((f.get("fixture") or {}).get("id")) == fixture_id
)

if st.button("Analyser le match", type="primary"):
    with st.spinner("Analyse des données disponibles..."):
        st.session_state["analysis"] = agent.analyze_fixture(selected_fixture)
        st.session_state["analysis_fixture_id"] = fixture_id

analysis = st.session_state.get("analysis")
if not analysis or st.session_state.get("analysis_fixture_id") != fixture_id:
    st.info("Lance l'analyse pour afficher les résultats.")
    st.stop()

st.markdown(f"### {analysis['home']} — {analysis['away']}")
st.write(f"**Compétition :** {analysis['league']} · **Date :** {analysis['date']}")
c1, c2, c3 = st.columns(3)
if analysis.get("home_logo"):
    c1.image(analysis["home_logo"], width=75)
if analysis.get("away_logo"):
    c3.image(analysis["away_logo"], width=75)
c2.metric("Sources disponibles", f"{sum(v == '✅' for v in analysis['diag'].values())}/{len(analysis['diag'])}")

st.markdown('<div class="section-title">Diagnostic des sources</div>', unsafe_allow_html=True)
st.dataframe([{"Source": k, "État": v} for k, v in analysis["diag"].items()],
             use_container_width=True, hide_index=True)

st.markdown('<div class="section-title">Probabilités du modèle</div>', unsafe_allow_html=True)
outcomes = analysis["bn"]["outcome"]
m1, m2, m3 = st.columns(3)
m1.metric(f"Victoire domicile ({analysis['home']})", f"{outcomes['1']:.2f} %")
m2.metric("Match nul", f"{outcomes['N']:.2f} %")
m3.metric(f"Victoire extérieur ({analysis['away']})", f"{outcomes['2']:.2f} %")
st.caption(f"Somme des probabilités : {sum(outcomes.values()):.2f} %")
st.write("**Posterior sur la variable latente Strength**")
st.dataframe([{"État latent": str(k), "Probabilité": f"{v * 100:.2f} %"}
              for k, v in analysis["bn"]["posterior"].items()],
             use_container_width=True, hide_index=True)
st.write("**Signaux utilisés :**", analysis["bn"]["signals"] or "Aucun signal disponible.")

if analysis.get("poisson"):
    st.write("**Modèle de Poisson**")
    st.json(analysis["poisson"])
st.write("**Style statistique**")
st.write(f"- Domicile : {analysis['style_home']}")
st.write(f"- Extérieur : {analysis['style_away']}")

st.markdown('<div class="section-title">Contrôle logique</div>', unsafe_allow_html=True)
logic = analysis["logic"]
st.write(f"Statut : **{logic['status']}** — {logic['msg']}")

st.markdown('<div class="section-title">Apprentissage et validation</div>', unsafe_allow_html=True)
learning = analysis["learning"]
ratio = learning["ratio"]
st.write(f"Observations terminées : {learning['n_completed']}")
st.write(f"Paramètres libres : {ratio['n_parametres']}")
st.write(f"Minimum selon le ratio 1/10 : {ratio['minimum_requis']}")
st.write(f"Ratio paramètres/observations : {ratio['ratio']}")
st.write("Entraînement autorisé selon le seuil :", "Oui" if ratio["suffisant"] else "Non")
if learning.get("log_loss"):
    st.write("Log-loss historique :", learning["log_loss"])
else:
    st.caption("Log-loss indisponible : aucune observation complète valide.")

pending = agent.learning.pending()
if pending:
    st.markdown("**Enregistrer le résultat réel d'un match terminé**")
    pending_options = {
        str(item["fixture_id"]): f"Match #{item['fixture_id']} — {item.get('fixture_date') or item['timestamp']}"
        for item in pending
    }
    pending_id = st.selectbox("Match", list(pending_options), format_func=lambda x: pending_options[x])
    actual = st.radio("Résultat observé", ["1", "N", "2"], horizontal=True)
    if st.button("Enregistrer le résultat réel"):
        if agent.learning.mark_result(int(pending_id), actual):
            st.success("Résultat enregistré.")
            st.rerun()

st.markdown('<div class="section-title">Audit descriptif</div>', unsafe_allow_html=True)
st.json(analysis["fairness"])
st.caption("L'écart affiché est un écart d'accuracy entre groupes, pas une mesure de calibration.")

st.markdown('<div class="section-title">Synthèse</div>', unsafe_allow_html=True)
st.write(analysis["llm_analysis"])

with st.expander("Traçabilité"):
    st.dataframe(analysis["trace"], use_container_width=True, hide_index=True)
    if st.button("Exporter la trace"):
        path = agent.save_trace()
        st.success(f"Trace enregistrée : {path}")

st.caption("QuantFoot — les performances prédictives ne sont pas établies sans validation chronologique indépendante.")
