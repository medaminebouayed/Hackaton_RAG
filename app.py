import streamlit as st

st.set_page_config(
    page_title="Système RAG - Accueil",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Système RAG (Retrieval-Augmented Generation)")
st.markdown("""
Bienvenue dans le tableau de bord de votre système RAG !

Veuillez sélectionner une page dans le menu latéral à gauche pour commencer :
- **📥 Ingestion PDFs** : Pour charger vos documents PDF, les découper et les vectoriser dans la base de données PostgreSQL.
- **💬 Chatbot RAG** : Pour poser des questions et interagir avec l'assistant IA basé sur vos documents.
""")
