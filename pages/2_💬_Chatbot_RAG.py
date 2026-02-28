import os
import sys
import streamlit as st

# Ajouter le dossier parent au path pour importer rag_chatbot
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_chatbot import RAGGroq

st.set_page_config(page_title="Chatbot RAG", page_icon="💬", layout="wide")
st.title("💬 Chatbot RAG (Groq & PostgreSQL)")

@st.cache_resource
def get_rag_system():
    return RAGGroq(top_k=3)

rag = get_rag_system()

# Initialisation de l'historique de chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher l'historique des messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Entrée utilisateur
if prompt := st.chat_input("Posez votre question..."):
    # Ajouter la question de l'utilisateur à l'historique
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Obtenir la réponse de l'assistant
    with st.chat_message("assistant"):
        with st.spinner("Réflexion en cours..."):
            try:
                # 1. Récupération des fragments
                hits = rag.retrieve(prompt)
                
                if hits:
                    # Optionnel : Afficher les fragments récupérés dans un expander
                    with st.expander("Voir les fragments récupérés (Sources)"):
                        for i, h in enumerate(hits, 1):
                            st.markdown(f"**Source {i}** (Score: {h.score:.4f} | Document ID: {h.id_document})")
                            st.info(h.texte_fragment)
                    
                    # 2. Génération de la réponse
                    answer = rag.generate(prompt, hits)
                else:
                    answer = "Je ne trouve pas de documents pertinents dans la base de données pour répondre à cette question (la table est peut-être vide)."
                
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                    
            except Exception as e:
                st.error(f"Une erreur s'est produite : {e}")
