import os
import glob
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Tuple


def extract_text_from_pdf(pdf_path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def load_knowledge_files(folder: str) -> List[Tuple[str, str]]:
    # Load all .ts and .pdf files from the folder
    docs = []
    for path in glob.glob(os.path.join(folder, "*.ts")):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    for path in glob.glob(os.path.join(folder, "*.pdf")):
        try:
            text = extract_text_from_pdf(path)
            docs.append((os.path.basename(path), text))
        except Exception as e:
            print(f"Failed to extract {path}: {e}")
    return docs


def split_text(text, size=500, overlap=100):
    # Split text into overlapping chunks
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i : i + size])
        i += size - overlap
    return chunks


def embed(texts, model):
    # Get embeddings for a list of texts
    return model.encode(texts)


def build_kb(folder, model):
    # Build in-memory knowledge base of chunks and embeddings from .ts and .pdf
    kb = []
    for fname, text in load_knowledge_files(folder):
        if not text.strip():
            continue
        chunks = split_text(text)
        vectors = embed(chunks, model)
        for chunk, vec in zip(chunks, vectors):
            kb.append({"file": fname, "chunk": chunk, "vec": vec})
    return kb


def search(claim, kb, model, topk=3):
    # Find top-k most similar chunks to the claim
    claim_vec = embed([claim], model)[0]
    scored = []
    for entry in kb:
        v = entry["vec"]
        sim = np.dot(claim_vec, v) / (np.linalg.norm(claim_vec) * np.linalg.norm(v))
        scored.append((sim, entry))
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:topk]


def main():
    folder = "./knowledge"
    os.makedirs(folder, exist_ok=True)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    kb = build_kb(folder, model)
    claim = input("Enter patent claim: ")
    results = search(claim, kb, model)
    for sim, entry in results:
        print(
            f"\nFile: {entry['file']}\nScore: {sim:.2f}\nSection:\n{entry['chunk']}\n"
        )


if __name__ == "__main__":
    main()
