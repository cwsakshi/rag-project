from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pypdf import PdfReader

# ── Step 1: Extract text from PDF ──────────────────────────────────────
def load_pdf(filepath):
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# ── Step 2: Chunk by SENTENCES, not characters ─────────────────────────
def chunk_text(text, chunk_size=2, overlap=1):
    """
    Split by sentences, group them into chunks of `chunk_size` sentences.
    overlap = how many sentences to repeat between chunks.
    This prevents cutting words mid-stream.
    """
    # Split on period followed by space or newline
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip()) 
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = " ".join(sentences[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

# ── Step 3: Build search index ─────────────────────────────────────────
def build_index(chunks, model):
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))
    return index

# ── Step 4: Search ─────────────────────────────────────────────────────
def search(query, index, chunks, model, top_k=3):
    # Never ask for more results than chunks available
    top_k = min(top_k, len(chunks))
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding).astype("float32"), k=top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "rank": i + 1,
            "score": round(float(distances[0][i]), 3),
            "text": chunks[idx].strip()
        })
    return results

# ── Run it ─────────────────────────────────────────────────────────────
print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Reading PDF...")
raw_text = load_pdf("/Users/sakshisingh/rag-project/document.pdf")
print(f"\nRaw text extracted:\n{raw_text}\n")  # so you can see what was read

chunks = chunk_text(raw_text, chunk_size=2, overlap=1)
print(f"Split into {len(chunks)} chunks:")
for i, c in enumerate(chunks):
    print(f"  Chunk {i+1}: {c}")

print("\nBuilding search index...")
index = build_index(chunks, model)

# Test queries
test_queries = [
    "how do I return a damaged product?",
    "how long does shipping take?",
    "what payment methods do you accept?",
]

print("\n" + "="*60)
for query in test_queries:
    print(f"\nQuery: '{query}'")
    results = search(query, index, chunks, model)
    for r in results:
        print(f"  {r['rank']}. [score: {r['score']}] {r['text']}")
print("="*60)