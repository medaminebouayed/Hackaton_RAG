import os
from pathlib import Path
from typing import List

import numpy as np
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ====== Ton code, repris ======

def build_dsn() -> str:
    load_dotenv()
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5433")
    db = os.getenv("PGDATABASE", "recherche_semantique")
    user = os.getenv("PGUSER", "postgres")
    pwd = os.getenv("PGPASSWORD", "")
    return f"host={host} port={port} dbname={db} user={user} password={pwd}"

def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    parts: List[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        if t.strip():
            parts.append(t)
    return "\n".join(parts)

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks

def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def run_ingest(pdf_dir: str, chunk_size: int, overlap: int):
    load_dotenv()
    pdf_dir_path = Path(pdf_dir)
    if not pdf_dir_path.exists():
        raise RuntimeError(f"PDF_DIR not found: {pdf_dir_path.resolve()}")

    dsn = build_dsn()
    conn = psycopg2.connect(dsn)
    register_vector(conn)

    model = load_model()

    inserted_total = 0
    pdf_files = sorted([p for p in pdf_dir_path.glob("*.pdf") if p.is_file()])
    if not pdf_files:
        return {"pdfs": 0, "inserted": 0, "chunks": 0}

    try:
        with conn.cursor() as cur:
            for doc_id, pdf_path in enumerate(pdf_files, start=1):
                text = extract_text_from_pdf(pdf_path)
                if not text.strip():
                    continue

                chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
                if not chunks:
                    continue

                embs = model.encode(chunks, normalize_embeddings=True)
                embs = np.asarray(embs, dtype=np.float32)

                batch = [(doc_id, frag, vec) for frag, vec in zip(chunks, embs)]
                cur.executemany(
                    "INSERT INTO embeddings (id_document, texte_fragment, vecteur) VALUES (%s, %s, %s)",
                    batch,
                )
                conn.commit()
                inserted_total += len(batch)

        return {"pdfs": len(pdf_files), "chunks": sum(1 for _ in range(inserted_total)), "inserted": inserted_total}
    finally:
        conn.close()


