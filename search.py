import numpy as np
import psycopg2
from sentence_transformers import SentenceTransformer
from pgvector.psycopg2 import register_vector

DB = dict(
    host="localhost",
    database="recherche_semantique",
    user="postgres",
    password=os.getenv("PGPASSWORD", ""),
    port="5433",
)

def cosine_sim_matrix(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    # cosine(A_i, b) for all rows
    A_norm = np.linalg.norm(A, axis=1) + 1e-12
    b_norm = np.linalg.norm(b) + 1e-12
    return (A @ b) / (A_norm * b_norm)

def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 384 dims
    question = input("Question : ").strip()
    q = model.encode(question, normalize_embeddings=True).astype(np.float32)

    conn = psycopg2.connect(**DB)
    register_vector(conn)
    cur = conn.cursor()

    cur.execute("SELECT id, id_document, texte_fragment, vecteur FROM public.embeddings;")
    rows = cur.fetchall()

    ids = [r[0] for r in rows]
    doc_ids = [r[1] for r in rows]
    texts = [r[2] for r in rows]
    V = np.vstack([np.asarray(r[3], dtype=np.float32) for r in rows])

    sims = cosine_sim_matrix(V, q)

    topk = 3
    top_idx = np.argsort(-sims)[:topk]

    print("\nRESULTATS:\n")
    for rank, i in enumerate(top_idx, start=1):
        print(f"Résultat {rank}")
        print("Texte :", texts[i])
        print("Score :", round(float(sims[i]), 2))
        print(f"id_document: {doc_ids[i]} | id: {ids[i]}\n")

    cur.close()
    conn.close()

if __name__ == "__main__":
    main()