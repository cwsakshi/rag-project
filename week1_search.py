from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Step 1: Your "documents" — pretend these are chunks from a PDF
documents = [
    "I want to cancel my order and get a refund.",
    "How do I track my delivery status?",
    "What is your return policy for damaged items?",
    "I never received my package, it says delivered.",
    "Can I change the delivery address after placing an order?",
    "My payment was charged twice, I need help.",
]

# Step 2: Load an embedding model (downloads ~90MB first time)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 3: Convert all documents to embeddings (vectors)
embeddings = model.encode(documents)
print(f"Each document is now a vector of {embeddings.shape[1]} numbers")

# Step 4: Build a FAISS index (your searchable vector store)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))
print(f"Indexed {index.ntotal} documents")

# Step 5: Search with a new query
query = "my shipment hasn't arrived"
query_embedding = model.encode([query])

# Find top 3 most similar documents
distances, indices = index.search(np.array(query_embedding), k=3)

print(f"\nQuery: '{query}'")
print("\nTop 3 most relevant chunks:")
for i, idx in enumerate(indices[0]):
    print(f"  {i+1}. [{distances[0][i]:.3f}] {documents[idx]}")