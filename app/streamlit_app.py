"""Étape 8 — Interface de discussion (Streamlit).

L'interface ne contient AUCUNE logique RAG : elle appelle l'API de l'étape 7.
Séparer l'interface (front-end) du moteur (back-end) permet de les faire évoluer,
de les tester et de les déployer indépendamment.

Déroulé d'une question : POST /ask/stream. L'API renvoie d'abord le contexte
(sources, refus éventuel), puis la réponse morceau par morceau : les premiers
mots s'affichent en quelques secondes, sans attendre la fin de la génération.

Lancement (l'API doit tourner) :
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pour « import api_client »
import api_client  # noqa: E402

EXAMPLES = [
    "J'ai cliqué sur un lien dans un mail suspect, que faire ?",
    "Combien de caractères pour un bon mot de passe ?",
    "Mes fichiers sont chiffrés et on me demande une rançon",
    "Faut-il installer les mises à jour de mon téléphone ?",
]

st.set_page_config(page_title="CyberRAG", page_icon="🛡️", layout="centered")


# --------------------------------------------------------------------------- #
# Barre latérale : état de l'API, réglages, exemples
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("🛡️ CyberRAG")
    st.caption("Assistant de cybersécurité qui répond à partir des fiches officielles de cybermalveillance.gouv.fr.")

    status = api_client.health()
    if status is None:
        st.error("API injoignable", icon="🔴")
    elif not status.get("models_loaded"):
        st.warning("API en ligne, modèles non chargés", icon="🟠")
    else:
        st.success("API en ligne", icon="🟢")

    k = st.slider("Segments récupérés (k)", min_value=1, max_value=8, value=4,
                  help="Nombre de segments du corpus donnés au LLM. Plus k est grand, plus le contexte est riche… et la réponse lente.")

    st.subheader("Exemples")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending_question = example

    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state.messages = []

    st.divider()
    st.caption("⚠️ Projet pédagogique. En cas d'incident réel, rendez-vous sur "
               "[cybermalveillance.gouv.fr](https://www.cybermalveillance.gouv.fr).")


# --------------------------------------------------------------------------- #
# Affichage d'une réponse
# --------------------------------------------------------------------------- #
def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['number']}] [{s['title']}, page {s['page']}]({api_client.source_link(s)})**")
            st.caption(f"« {s['excerpt']}… »")


def _chain(first: str, rest):
    yield first
    yield from rest


def render_assistant(message: dict) -> None:
    if message.get("refused"):
        st.info(message["content"], icon="🤷")
    elif message.get("error"):
        st.error(message["content"], icon="⚠️")
    else:
        st.markdown(message["content"])
    render_sources(message.get("sources", []))
    if message.get("meta"):
        st.caption(message["meta"])


# --------------------------------------------------------------------------- #
# Conversation
# --------------------------------------------------------------------------- #
st.title("Posez votre question de cybersécurité")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_assistant(message)

question = st.chat_input("Ex. : que faire si mon compte a été piraté ?")
question = question or st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # Streaming : l'API envoie d'abord le contexte (sources, refus éventuel),
        # puis la réponse morceau par morceau, affichée au fil de l'eau.
        info: dict = {}

        def tokens(events):
            for event in events:
                if event["type"] == "token":
                    yield event["text"]
                else:
                    info[event["type"]] = event

        try:
            events = api_client.ask_stream(question, k)
            with st.spinner("Recherche dans les fiches…"):
                ctx = next(events)  # le contexte arrive en premier (< 1 s)
            if ctx["refused"]:
                text = "".join(tokens(events))
                st.info(text, icon="🤷")
            else:
                # Les sources s'affichent tout de suite, pendant que le LLM les lit.
                render_sources(ctx["sources"])
                stream = tokens(events)
                with st.spinner("Le modèle lit les sources et prépare sa réponse…"):
                    first = next(stream, "")
                text = st.write_stream(_chain(first, stream))
            done = info.get("done", {})
            message = {
                "role": "assistant",
                "content": text,
                "refused": ctx["refused"],
                "sources": ctx["sources"],
                "meta": f"🎯 pertinence {ctx['best_score']:.3f} · ⏱ recherche {ctx['retrieval_seconds']} s, "
                        f"génération {done.get('generation_seconds', '?')} s",
            }
            st.caption(message["meta"])
        except api_client.ApiError as exc:
            message = {"role": "assistant", "content": str(exc), "error": True}
            render_assistant(message)
    st.session_state.messages.append(message)
