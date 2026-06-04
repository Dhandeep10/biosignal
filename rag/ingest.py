# rag/ingest.py

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os

PDF_DIR = "knowledge_base/pdfs"
INDEX_DIR = "knowledge_base/faiss_index"


def _embedding_device() -> str:
    return os.getenv("BIOSIGNAL_EMBEDDING_DEVICE", "cpu")


def clean_text(text: str) -> str:
    """Clean noisy medical PDF text."""
    lines = text.split("\n")
    cleaned = []

    for l in lines:
        l = l.strip()

        # Remove very short lines
        if len(l) < 20:
            continue

        # Remove references / noise
        if any(x in l.lower() for x in [
            "doi", "pmid", "http", "www", "copyright"
        ]):
            continue

        # Remove citation-heavy lines
        if l.count(",") > 5:
            continue

        # Remove numbered references
        if l[:3].isdigit():
            continue

        cleaned.append(l)

    return "\n".join(cleaned)


def load_documents():
    """Load PDFs and TXT files into documents."""
    all_docs = []

    for fname in os.listdir(PDF_DIR):
        path = os.path.join(PDF_DIR, fname)

        if fname.endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs = loader.load()

            for d in docs:
                d.page_content = clean_text(d.page_content)
                d.metadata["source_file"] = fname

            all_docs.extend(docs)
            print(f"Loaded {fname}: {len(docs)} pages")

        elif fname.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            text = clean_text(text)

            doc = Document(
                page_content=text,
                metadata={"source_file": fname}
            )

            all_docs.append(doc)
            print(f"Loaded {fname}: 1 document")

    return all_docs


def ingest_pdfs():
    """Main ingestion pipeline."""

    # Load documents
    all_docs = load_documents()

    # Chunking (~450 characters)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks = splitter.split_documents(all_docs)
    print(f"\nTotal chunks: {len(chunks)}")

    # Embeddings (MPNet)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": _embedding_device()},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Build FAISS index
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(INDEX_DIR, exist_ok=True)
    vectorstore.save_local(INDEX_DIR)

    print(f"FAISS index saved to {INDEX_DIR}")
    return vectorstore


if __name__ == "__main__":
    ingest_pdfs()