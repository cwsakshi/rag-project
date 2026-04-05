import re
import os
import numpy as np
import faiss
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ── 1. Load and chunk the PDF ──────────────────────────────────────────
def load_pdf(filepath):
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def chunk_text(text, chunk_size=2, overlap=1):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    i = 0

    while i < len(sentences):
        chunks.append(" ".join(sentences[i:i + chunk_size]))
        i += chunk_size - overlap

    return chunks


# ── 2. Build the FAISS search index ────────────────────────────────────
def build_index(chunks, model):
    embeddings = model.encode(chunks).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index


# ── 3. Save index and chunks to disk ───────────────────────────────────
def save_index(index, chunks, index_path="faiss.index", chunks_path="chunks.txt"):
    faiss.write_index(index, index_path)

    with open(chunks_path, "w") as f:
        for chunk in chunks:
            f.write(chunk.replace("\n", " ") + "\n---\n")

    print(f"Saved {len(chunks)} chunks to disk.")


# ── 4. Load index and chunks from disk ─────────────────────────────────
def load_index(index_path="faiss.index", chunks_path="chunks.txt"):
    index = faiss.read_index(index_path)

    with open(chunks_path, "r") as f:
        content = f.read()

    chunks = [c.strip() for c in content.split("\n---\n") if c.strip()]

    print(f"Loaded {len(chunks)} chunks from disk.")

    return index, chunks


# ── 5. Retrieve relevant chunks ────────────────────────────────────────
def retrieve(query, index, chunks, model, top_k=3):
    top_k = min(top_k, len(chunks))

    query_vec = model.encode([query]).astype("float32")

    distances, indices = index.search(query_vec, k=top_k)

    return [chunks[i] for i in indices[0]]


# ── 6. Generate answer using local LLM ─────────────────────────────────
def generate_answer(query, retrieved_chunks):

    context = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)

    prompt = f"""
You are a helpful assistant.

Answer the user's question using ONLY the context below.
If the answer is not present, say:
"I don't have that information."

Context:
{context}

Question: {query}

Answer:
"""

    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


# ── 7. Main Setup ──────────────────────────────────────────────────────
print("Setting up RAG system...")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load index if it already exists
if os.path.exists("faiss.index") and os.path.exists("chunks.txt"):

    print("Found existing index — loading from disk...")

    index, chunks = load_index()

else:

    print("No index found — building from scratch...")

    raw_text = load_pdf("document.pdf")

    chunks = chunk_text(raw_text)

    index = build_index(chunks, embed_model)

    save_index(index, chunks)


print(f"Ready. Indexed {len(chunks)} chunks.\n")


# ── 8. Chat Loop ───────────────────────────────────────────────────────
print("Ask me anything about the document. Type 'quit' to exit.\n")

while True:

    query = input("You: ").strip()

    if query.lower() in ("quit", "exit", "q"):
        print("Bye!")
        break

    if not query:
        continue

    # Retrieve relevant chunks
    relevant_chunks = retrieve(query, index, chunks, embed_model)

    print("\nRetrieved context:")
    for c in relevant_chunks:
        print("-", c[:120])

    # Generate answer
    answer = generate_answer(query, relevant_chunks)

    print(f"\nAssistant: {answer}\n")
    print("-" * 50 + "\n")