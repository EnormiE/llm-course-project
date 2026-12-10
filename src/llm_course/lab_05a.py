"""
python -m pip install "transformers==4.57.6" "lm-format-enforcer==0.11.3"
python -m pip install sentence-transformers faiss-cpu
"""

import json
from pathlib import Path
import numpy as np

query = np.array([1.0, 0.0])
vectors = {
    "ten_sam_kierunek": np.array([1.0, 0.0]),
    "dluzszy_w_tym_samym_kierunku": np.array([10.0, 0.0]),
    "ukosny": np.array([0.8, 0.6]),
    "przeciwny": np.array([-1.0, 0.0]),
}

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm_product = np.linalg.norm(a) * np.linalg.norm(b)
    if norm_product == 0:
        raise ValueError("Cosinus nie jest określony dla wektora zerowego")
    return float(np.dot(a, b) / norm_product)

for name, vector in vectors.items():
    print(name, "iloczyn=", float(query @ vector), "cosinus=", cosine(query, vector))

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Nie można normalizować wektora zerowego")
    return matrix / norms

matrix = np.stack(list(vectors.values())).astype("float32")
unit_vectors = l2_normalize(matrix)
print("Normy:", np.linalg.norm(unit_vectors, axis=1))
print("Iloczyn po normalizacji:", unit_vectors @ l2_normalize(query[None, :])[0])


from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DOCS = [
    {
        "doc_id": "assessment", "source": "ocenianie.md",
        "text": "Student może poprawić kolokwium jeden raz. Zgłoszenie poprawy odbywa się przez formularz prowadzącego. Prowadzący podaje termin poprawy co najmniej tydzień przed sprawdzianem.\n\nPo zaliczeniu poprawy w systemie zapisuje się nowy wynik.",
    },
    {
        "doc_id": "exam", "source": "sesja.md",
        "text": "Egzamin można powtórzyć w wyznaczonym terminie poprawkowym. Datę terminu poprawkowego publikuje dziekanat.\n\nWynik z terminu poprawkowego trafia do systemu ocen.",
    },
    {
        "doc_id": "library-hours", "source": "biblioteka-godziny.md",
        "text": "Biblioteka uczelni jest otwarta od poniedziałku do piątku w godzinach 8:00–18:00.\n\nW soboty czytelnia jest zamknięta.",
    },
    {
        "doc_id": "python-library", "source": "python.md",
        "text": "Python zawiera bibliotekę standardową dostępną po instalacji języka.\n\nPakiety zewnętrzne instaluje się osobno, na przykład przez pip.",
    },
    {
        "doc_id": "technical-procedure", "source": "procedura-usos.md",
        "text": "Procedura USOS-2026-17A dotyczy odblokowania konta studenta po trzech nieudanych próbach logowania.\n\nWłaściciel konta może złożyć wniosek o reset hasła w punkcie pomocy technicznej.",
    },
    {
        "doc_id": "scholarship", "source": "stypendium.md",
        "text": "Wniosek o stypendium naukowe należy złożyć do 15 października.\n\nNiekompletne wnioski wracają do uzupełnienia.",
    },
    {
        "doc_id": "dorm", "source": "akademik.md",
        "text": "Mieszkaniec akademika zgłasza usterkę przez formularz administracji.\n\nW zgłoszeniu podaje numer pokoju i opis awarii.",
    },
    {
        "doc_id": "workshops", "source": "warsztaty.md",
        "text": "Udział w warsztatach z programowania jest bezpłatny. Rejestracja wymaga formularza.\n\nLiczba miejsc jest ograniczona.",
    },
]

QUESTIONS = [
    {"query": "Ile razy wolno powtórzyć kolokwium?", "relevant_doc_id": "assessment"},
    {"query": "W jakich godzinach działa biblioteka w piątek?", "relevant_doc_id": "library-hours"},
    {"query": "Czego dotyczy USOS-2026-17A?", "relevant_doc_id": "technical-procedure"},
    {"query": "Czy trzeba zapłacić za warsztaty z programowania?", "relevant_doc_id": "workshops"},
]

embedder = SentenceTransformer(MODEL_NAME)
texts = [doc["text"] for doc in DOCS]
embeddings = np.asarray(
    embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True),
    dtype="float32",
)
assert embeddings.shape[0] == len(DOCS)
print("Kształt macierzy:", embeddings.shape)  # [liczba dokumentów, wymiar]
print("Normy wektorów:", np.round(np.linalg.norm(embeddings, axis=1), 3))


def encode_query(question: str) -> np.ndarray:
    return np.asarray(
        embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True),
        dtype="float32",
    )
    
def search_numpy(question: str, k: int = 3) -> list[dict]:
    if k < 1:
        raise ValueError("k musi być dodatnie")
    query_vector = encode_query(question)[0]           # [d]
    scores = embeddings @ query_vector                # [liczba dokumentów]
    order = np.argsort(-scores, kind="stable")[:k]
    return [
        {**DOCS[int(i)], "score": float(scores[i]), "rank": rank}
        for rank, i in enumerate(order, start=1)
    ]

question = QUESTIONS[0]["query"]
for hit in search_numpy(question):
    print(hit["rank"], hit["doc_id"], round(hit["score"], 3))


import faiss

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(np.ascontiguousarray(embeddings))
assert index.ntotal == len(DOCS)

def search_faiss(question: str, k: int = 3) -> list[dict]:
    if k < 1:
        raise ValueError("k musi być dodatnie")
    scores, ids = index.search(encode_query(question), min(k, len(DOCS)))
    return [
        {**DOCS[int(i)], "score": float(score), "rank": rank}
        for rank, (score, i) in enumerate(zip(scores[0], ids[0]), start=1)
        if i >= 0
    ]

for hit in search_faiss(question):
    print(hit["rank"], hit["doc_id"], round(hit["score"], 3))


results = []
for case in QUESTIONS:
    numpy_hits = search_numpy(case["query"], k=3)
    faiss_hits = search_faiss(case["query"], k=3)
    numpy_ids = [hit["doc_id"] for hit in numpy_hits]
    faiss_ids = [hit["doc_id"] for hit in faiss_hits]
    print(case["query"], "numpy:", numpy_ids, "FAISS:", faiss_ids)
    results.append({
        **case,
        "numpy_top3": numpy_hits,
        "faiss_top3": faiss_hits,
        "same_order": numpy_ids == faiss_ids,
    })

Path("../../logs/lab05_corpus.json").write_text(
    json.dumps(DOCS, ensure_ascii=False, indent=2), encoding="utf-8"
)
Path("../../logs/ab05a_search.json").write_text(
    json.dumps({
        "model": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Zapisano lab05_corpus.json i lab05a_search.json")