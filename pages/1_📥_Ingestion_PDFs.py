import os
import streamlit as st
import sys

# Ajouter le dossier parent au path pour importer ingest_app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest_app import run_ingest

st.set_page_config(page_title="Ingestion PDFs", page_icon="📥", layout="wide")
st.title("📥 Ingestion PDF → PostgreSQL (embeddings)")

pdf_dir = st.text_input("Dossier PDF", value=os.getenv("PDF_DIR", "./enzymes"))
chunk_size = st.slider("Chunk size (caractères)", 200, 2000, 900, 50)
overlap = st.slider("Overlap (caractères)", 0, 500, 150, 10)

if st.button("🚀 Lancer ingestion"):
    with st.spinner("Ingestion en cours..."):
        try:
            stats = run_ingest(pdf_dir, chunk_size, overlap)
            st.success("✅ Ingestion terminée")
            st.json(stats)
        except Exception as e:
            st.error(str(e))
