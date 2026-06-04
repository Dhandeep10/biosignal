from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
import hashlib
from functools import lru_cache

INDEX_DIR = "knowledge_base/faiss_index"


def _embedding_device() -> str:
    return os.getenv("BIOSIGNAL_EMBEDDING_DEVICE", "cpu")


# -------------------------------
# 🔧 Utility: Normalize classification
# -------------------------------
def normalize_classification(cls: str) -> str:
    if not cls:
        return None

    cls = cls.lower()

    if "af" in cls:
        return "afib"
    if "pvc" in cls:
        return "pvc"
    if "brady" in cls:
        return "bradycardia"

    return cls


@lru_cache(maxsize=1)
def _load_index():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": _embedding_device()},
        encode_kwargs={"normalize_embeddings": True},
    )

    allow_unsafe = os.getenv("BIOSIGNAL_ALLOW_FAISS_UNSAFE_DESERIALIZATION", "1") == "1"

    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=allow_unsafe,
    )
    return vectorstore


def retrieve(query: str, classification: str = None, k: int = 4) -> list[dict]:
    vs = _load_index()

    classification = normalize_classification(classification)

    queries = [query]

    keywords = ["rr interval", "p wave", "qrs", "ecg", "rhythm"]

    if classification and classification not in ["normal", "unknown"]:
        queries.extend([
            f"ECG characteristics of {classification}",
            f"ECG findings {classification} diagnosis criteria",
            f"management guidelines for {classification}",
        ])

        if classification == "afib":
            keywords.extend(["fibrillatory", "irregular", "absent p waves"])
        elif classification == "pvc":
            keywords.extend(["premature", "wide qrs", "compensatory pause"])
        elif classification == "bradycardia":
            keywords.extend(["slow", "av block", "escape rhythm"])
        else:
            keywords.append(classification)

    all_docs = []
    for q in queries:
        docs = vs.max_marginal_relevance_search(
            q,
            k=4,
            fetch_k=15,
        )
        all_docs.extend(docs)

    unique_docs = []
    seen = set()
    for doc in all_docs:
        key_src = doc.metadata.get("source_file", "unknown")
        key_txt = hashlib.sha1(doc.page_content.encode("utf-8", errors="ignore")).hexdigest()
        key = f"{key_src}:{key_txt}"
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    KEYWORD_WEIGHTS = {
        "rr interval": 3,
        "p wave": 2,
        "fibrillatory": 3,
        "irregular": 2,
        "qrs": 1,
        "ecg": 1,
        "rhythm": 1,
    }

    scored = []
    for d in unique_docs:
        text = d.page_content.lower()

        keyword_score = sum(
            KEYWORD_WEIGHTS.get(kw, 1)
            for kw in keywords
            if kw in text
        )

        scored.append((keyword_score, d))

    scored = [s for s in scored if s[0] > 0]

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for _, d in scored[:k]:
        results.append({
            "content": d.page_content,
            "source": d.metadata.get("source_file", "unknown"),
        })

    return results


def retrieve_with_scores(query: str, k: int = 4) -> list[dict]:
    vs = _load_index()

    docs = vs.similarity_search_with_score(query, k=k)

    return [
        {
            "content": d[0].page_content,
            "source": d[0].metadata.get("source_file", "unknown"),
            "score": float(d[1]),
        }
        for d in docs
    ]