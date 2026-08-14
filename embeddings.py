import os
import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Load all documents
# --------------------------------------------------

DOCS_FOLDER = "docs"

documents = []
document_ids = []

for filename in sorted(os.listdir(DOCS_FOLDER)):

    if filename.endswith(".txt"):

        file_path = os.path.join(DOCS_FOLDER, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        documents.append(text)
        document_ids.append(filename)

print("Number of documents loaded:", len(documents))


# --------------------------------------------------
# 2. Chunking
# --------------------------------------------------
# For this assignment, each document itself
# is treated as one chunk.

chunks = documents
chunk_ids = document_ids

print("Number of chunks:", len(chunks))


# --------------------------------------------------
# 3. Load embedding model
# --------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded")


# --------------------------------------------------
# 4. Generate embeddings
# --------------------------------------------------

embeddings = model.encode(chunks)

print("Embeddings generated")
print("Number of embeddings:", len(embeddings))


# --------------------------------------------------
# 5. Create ChromaDB client
# --------------------------------------------------

client = chromadb.PersistentClient(path="./chroma_db")


# --------------------------------------------------
# 6. Create ChromaDB collection
# --------------------------------------------------

collection = client.get_or_create_collection(
    name="zepto_support"
)


# --------------------------------------------------
# 7. Store chunks + embeddings in ChromaDB
# --------------------------------------------------

collection.add(
    ids=chunk_ids,
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Documents stored in ChromaDB")


# --------------------------------------------------
# 8. Verify the collection
# --------------------------------------------------

print("Number of records in ChromaDB:",
      collection.count())