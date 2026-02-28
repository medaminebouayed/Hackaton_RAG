import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import psycopg2
from dotenv import load_dotenv
from groq import Groq
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer


@dataclass
class ChunkHit:
    id: int
    id_document: int
    texte_fragment: str
    score: float


def build_db_config():
    load_dotenv()
    return {
        "host": os.getenv("PGHOST", "localhost"),
        "port": int(os.getenv("PGPORT", "5432")),
        "database": os.getenv("PGDATABASE", "recherche_semantique"),
        "user": os.getenv("PGUSER", "postgres"),
        "password": os.getenv("PGPASSWORD", ""),
    }


def cosine_sim_matrix(V: np.ndarray, q: np.ndarray) -> np.ndarray:
    V_norm = np.linalg.norm(V, axis=1) + 1e-12
    q_norm = np.linalg.norm(q) + 1e-12
    return (V @ q) / (V_norm * q_norm)


class RAGGroq:
    def __init__(self, top_k: int = 3):
        load_dotenv()
        self.top_k = top_k
        self.db = build_db_config()
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # Groq client (API cloud)
        self.groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    def retrieve(self, question: str) -> List[ChunkHit]:
        qvec = self.embedder.encode(question, normalize_embeddings=True).astype(np.float32)

        conn = psycopg2.connect(**self.db)
        register_vector(conn)
        cur = conn.cursor()
        cur.execute("SELECT id, id_document, texte_fragment, vecteur FROM public.embeddings;")
        rows = cur.fetchall()
        cur.close()
        conn.close()

        if not rows:
            return []

        ids = [r[0] for r in rows]
        doc_ids = [r[1] for r in rows]
        texts = [r[2] for r in rows]
        V = np.vstack([np.asarray(r[3], dtype=np.float32) for r in rows])

        sims = cosine_sim_matrix(V, qvec)
        top_idx = np.argsort(-sims)[: self.top_k]

        hits = []
        for i in top_idx:
            hits.append(
                ChunkHit(
                    id=ids[i],
                    id_document=doc_ids[i],
                    texte_fragment=texts[i],
                    score=float(sims[i]),
                )
            )
        return hits

    def generate(self, question: str, hits: List[ChunkHit]) -> str:
        sources = []
        for k, h in enumerate(hits, start=1):
            sources.append(
                f"[Source {k} | doc={h.id_document} | chunk_id={h.id} | score={h.score:.3f}]\n{h.texte_fragment}"
            )
        context = "\n\n".join(sources)

        prompt = f"""
Tu es un assistant expert en boulangerie/pâtisserie.
Tu dois répondre UNIQUEMENT avec les informations dans les SOURCES.
Si la réponse n'est pas dans les sources, dis: "Je ne trouve pas l'information dans les documents fournis."

SOURCES:
{context}

QUESTION:
{question}

RÈGLES:
- Réponse claire et structurée.
- Quand tu cites un dosage ou chiffre, ajoute la source entre crochets (ex: [Source 2]).
- Ne pas inventer.

RÉPONSE:
""".strip()

        resp = self.groq.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role": "system", "content": "Réponds de façon précise et factuelle en citant les sources."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()


