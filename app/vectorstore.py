"""
Embeddings + Vector DB layer (slide 5 & 6): "sentence-transformers (MiniLM)
— free, local embeddings" + "ChromaDB — semantic search for resume–role
matching, question-bank retrieval (RAG)".

This module is the *only* place that talks to sentence-transformers /
ChromaDB. It embeds the seed question bank (app/data/seed_questions.json)
into a persisted collection (app/chroma_db/) and exposes
retrieve_questions() for the Question Generation Agent to do semantic
lookups.

The JSON file is the source of truth for question *content*; ChromaDB is
just a derived index over it. This split is what makes the admin
"Question bank" screen (Stage 6, slide 13) possible: add_question() /
delete_question() write straight to the JSON file (so the data survives
even if ChromaDB/sentence-transformers aren't installed) and update the
Chroma collection incrementally when they are available.

Both dependencies run fully locally (no API calls, no cost) — consistent
with using a hosted LLM (Groq) for the LLM layer.
"""

import json
import random
import uuid
from pathlib import Path
from typing import List, Optional

QUESTION_BANK_PATH = Path(__file__).parent / "data" / "seed_questions.json"
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "seed_questions"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_client = None
_collection = None
_embedder = None


class VectorStoreError(Exception):
    """Raised when chromadb / sentence-transformers aren't available or fail."""


# --- Question bank JSON file (source of truth for content) ----------------

def _load_question_bank() -> List[dict]:
    with QUESTION_BANK_PATH.open() as f:
        return json.load(f)


def _save_question_bank(questions: List[dict]) -> None:
    with QUESTION_BANK_PATH.open("w") as f:
        json.dump(questions, f, indent=2)


_bank_cache = {"sig": None, "data": []}


def _load_question_bank_cached() -> List[dict]:
    """Read-only view of the bank, re-read from disk only when the file changes
    (it used to be parsed several times per answer). Callers must not mutate
    the returned dicts; writers use _load_question_bank() for a fresh copy."""
    st = QUESTION_BANK_PATH.stat()
    sig = (st.st_mtime_ns, st.st_size)
    if _bank_cache["sig"] != sig:
        _bank_cache["data"] = _load_question_bank()
        _bank_cache["sig"] = sig
    return list(_bank_cache["data"])


def list_questions() -> List[dict]:
    """Read-only listing for the admin question-bank screen. Never touches
    ChromaDB, so it works even if embeddings aren't installed."""
    return _load_question_bank_cached()


def _norm(text: str) -> str:
    """'Power BI' / 'powerbi' / 'Power-BI' all compare equal."""
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def filter_questions(
    skill: str,
    job_role: str = "",
    difficulties: Optional[List[str]] = None,
    exclude_texts: Optional[List[str]] = None,
    strict_role: bool = True,
    shuffle: bool = False,
) -> List[dict]:
    """
    EXACT filter over the JSON bank (no embeddings needed): same skill
    (spacing/case-insensitive), role-specific or role "Any", and one of
    `difficulties`. Role-specific questions are listed before "Any" ones,
    and questions come back in `difficulties` preference order.

    Unlike retrieve_questions() (a soft semantic search that can return
    something off-topic), this never returns a question that doesn't
    match, which is what interview type / level selection needs.

    strict_role=False accepts questions tagged for any role (used when the
    candidate typed the topic themselves — "SQL" is SQL whatever the role),
    still listing role-specific ones first.

    shuffle=True breaks ties at random: the order by difficulty preference / role
    is kept, but questions that rank equally come back in a different order each
    call, so repeated sessions don't always start with the same bank question.
    """
    exclude = set(exclude_texts or [])
    want = _norm(skill)
    prefs = difficulties or ["easy", "medium", "hard"]
    matches = [
        q for q in _load_question_bank_cached()
        if _norm(q["skill"]) == want
        and q["difficulty"] in prefs
        and q["text"] not in exclude
        and (not strict_role or q["role"] == job_role or q["role"] == "Any")
    ]
    if shuffle:
        random.shuffle(matches)          # sort() below is stable, so this only reorders ties
    matches.sort(key=lambda q: (prefs.index(q["difficulty"]), q["role"] != job_role, q["role"] != "Any"))
    return matches


# --- Embeddings / ChromaDB (derived index) ---------------------------------

def _get_embedder():
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise VectorStoreError(
                "sentence-transformers is not installed. Run: "
                "pip install sentence-transformers"
            ) from exc
        except Exception as exc:
            # sentence_transformers pulls in `transformers`, which itself
            # optionally imports TensorFlow/Keras integrations. On an
            # environment with Keras 3 installed but no tf_keras shim,
            # that chain raises a ValueError (not ImportError) deep inside
            # transformers — this app never uses the TF backend at all, so
            # that failure shouldn't crash a request. Treat any import-time
            # failure the same way as "package not installed": degrade to
            # VectorStoreError instead of a raw 500.
            raise VectorStoreError(
                f"Could not import sentence-transformers (environment issue, "
                f"e.g. a TensorFlow/Keras version conflict — this app doesn't "
                f"need TensorFlow at all; try `pip install tf-keras` or "
                f"`pip uninstall tensorflow` to resolve it): {exc}"
            ) from exc
        try:
            _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception as exc:
            # Covers the model weights not being downloadable (no internet
            # access to Hugging Face, or an air-gapped machine before the
            # first successful run) — any of these should degrade the same
            # way as "package not installed" for callers, not crash them.
            raise VectorStoreError(
                f"Could not load the '{EMBEDDING_MODEL_NAME}' embedding model "
                f"(no internet access to Hugging Face on first run?): {exc}"
            ) from exc
    return _embedder


def _doc_text(q: dict) -> str:
    return f"{q['skill']} ({q['role']}, {q['difficulty']}): {q['text']}"


def _get_collection():
    global _client, _collection
    if _collection is None:
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Run: pip install chromadb"
            ) from exc

        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_or_create_collection(COLLECTION_NAME)

        if _collection.count() == 0:
            reindex()

    return _collection


def reindex() -> int:
    """
    Rebuilds the entire ChromaDB collection from the current JSON question
    bank. Called automatically on first use, and exposed to the admin via
    POST /admin/questions/reindex for after a bulk edit or after the LLM's
    embedding model becomes available post-hoc.
    Returns the number of questions indexed. Raises VectorStoreError if
    the embedding stack isn't available.
    """
    global _client, _collection
    if _client is None:
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Run: pip install chromadb"
            ) from exc
        _client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Drop and recreate so stale/deleted entries don't linger.
    try:
        _client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection = _client.get_or_create_collection(COLLECTION_NAME)

    questions = _load_question_bank()
    if not questions:
        return 0

    embedder = _get_embedder()
    texts = [_doc_text(q) for q in questions]
    embeddings = embedder.encode(texts).tolist()

    _collection.add(
        ids=[q["id"] for q in questions],
        embeddings=embeddings,
        documents=[q["text"] for q in questions],
        metadatas=[{"skill": q["skill"], "role": q["role"], "difficulty": q["difficulty"]} for q in questions],
    )
    return len(questions)


_query_cache: dict = {}


def _query_embedding(query: str) -> list:
    """Embeds a retrieval query once; repeated (skill, role, difficulty) lookups reuse it."""
    if query not in _query_cache:
        if len(_query_cache) > 512:
            _query_cache.clear()
        _query_cache[query] = _get_embedder().encode([query]).tolist()
    return _query_cache[query]


def retrieve_questions(
    skill: str,
    job_role: str,
    difficulty: str,
    exclude_texts: Optional[List[str]] = None,
    k: int = 3,
) -> List[dict]:
    """
    Semantic search over the seed question bank for questions relevant to
    `skill` + `job_role`, softly biased toward `difficulty`. Returns up to
    `k` candidates as {"text", "skill", "role", "difficulty"} dicts,
    ranked by relevance, excluding anything already asked this session.
    """
    collection = _get_collection()
    embedder = _get_embedder()

    query = f"{skill} ({job_role}, {difficulty})"
    query_embedding = _query_embedding(query)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k + len(exclude_texts or []), 10),
    )

    exclude_set = set(exclude_texts or [])
    candidates = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        if doc in exclude_set:
            continue
        candidates.append({"text": doc, **meta})
        if len(candidates) >= k:
            break

    return candidates


# --- Question bank management (admin dashboard, Stage 6) -------------------

def add_question(skill: str, role: str, difficulty: str, text: str) -> dict:
    """
    Appends a new question to the JSON bank and, if the embedding stack is
    available, indexes it into ChromaDB immediately. If ChromaDB/
    sentence-transformers aren't available, the question is still saved to
    the JSON file — it'll be picked up next time reindex() runs.
    Returns the new question dict (with its generated id).
    """
    question = {
        "id": uuid.uuid4().hex[:12],
        "skill": skill.strip(),
        "role": role.strip(),
        "difficulty": difficulty.strip().lower(),
        "text": text.strip(),
    }

    questions = _load_question_bank()
    questions.append(question)
    _save_question_bank(questions)

    try:
        collection = _get_collection()
        embedder = _get_embedder()
        vector = embedder.encode([_doc_text(question)]).tolist()
        collection.add(
            ids=[question["id"]],
            embeddings=vector,
            documents=[question["text"]],
            metadatas=[{"skill": question["skill"], "role": question["role"], "difficulty": question["difficulty"]}],
        )
    except VectorStoreError:
        pass  # Saved to JSON regardless; will be indexed on next reindex().

    return question


def delete_question(question_id: str) -> bool:
    """
    Removes a question from the JSON bank and, if possible, from ChromaDB.
    Returns True if a question with that id was found and removed.
    """
    questions = _load_question_bank()
    remaining = [q for q in questions if q["id"] != question_id]
    if len(remaining) == len(questions):
        return False  # nothing matched
    _save_question_bank(remaining)

    try:
        collection = _get_collection()
        collection.delete(ids=[question_id])
    except VectorStoreError:
        pass  # Removed from JSON regardless; reindex() will fully sync later.

    return True
