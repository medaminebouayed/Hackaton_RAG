import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def build_dsn() -> str:
    load_dotenv()
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5433")
    db = os.getenv("PGDATABASE", "recherche_semantique")
    user = os.getenv("PGUSER", "postgres")
    pwd = os.getenv("PGPASSWORD", "")
    return f"host={host} port={port} dbname={db} user={user} password={pwd}"


def extract_text_from_pdf(pdf_path: Path) -> str:
    # pypdf PdfReader + page.extract_text() :contentReference[oaicite:6]{index=6}
    reader = PdfReader(str(pdf_path))
    parts: List[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        if t.strip():
            parts.append(t)
    return "\n".join(parts)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """
    Chunk simple par caractères (robuste, facile).
    chunk_size/overlap à ajuster selon la qualité des enzymes.
    """
    text = " ".join(text.split())  # normalize spaces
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


def main():
    load_dotenv()
    pdf_dir = Path(os.getenv("PDF_DIR", "./enzymes"))
    if not pdf_dir.exists():
        raise RuntimeError(f"PDF_DIR not found: {pdf_dir.resolve()}")

    dsn = build_dsn()
    conn = psycopg2.connect(dsn)
    register_vector(conn)

    # Modèle imposé : all-MiniLM-L6-v2 (384 dims) :contentReference[oaicite:7]{index=7}
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    try:
        pdf_files = sorted([p for p in pdf_dir.glob("*.pdf") if p.is_file()])
        if not pdf_files:
            print(f"Aucun PDF trouvé dans: {pdf_dir.resolve()}")
            return

        with conn.cursor() as cur:
            for doc_id, pdf_path in enumerate(pdf_files, start=1):
                print(f"\n📄 Lecture: {pdf_path.name} (id_document={doc_id})")
                text = extract_text_from_pdf(pdf_path)

                if not text.strip():
                    print("  ⚠️ Texte vide (PDF scanné ?).")
                    continue

                chunks = chunk_text(text, chunk_size=900, overlap=150)
                print(f"  ✅ Chunks: {len(chunks)}")

                # Embeddings (option normalize_embeddings=True conseillé en cosine) :contentReference[oaicite:8]{index=8}
                embs = model.encode(chunks, normalize_embeddings=True)
                embs = np.asarray(embs, dtype=np.float32)

                if embs.shape[1] != 384:
                    raise ValueError(f"Dimension embeddings = {embs.shape[1]}, attendu 384")

                batch = []
                for frag, vec in zip(chunks, embs):
                    batch.append((doc_id, frag, vec))

                cur.executemany(
                    "INSERT INTO embeddings (id_document, texte_fragment, vecteur) VALUES (%s, %s, %s)",
                    batch,
                )
                conn.commit()
                print(f"  ✅ Inséré: {len(batch)} fragments")

        print("\n🎉 Ingestion terminée.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()