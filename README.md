## RAG Pipeline Architecture

The project implements a Retrieval-Augmented Generation (RAG) pipeline with four main stages: **ingestion → embedding → retrieval → generation**.

### 1. Ingestion

The ingestion stage loads the provided documents and splits them into chunks. The document/chunking code processes each document and creates smaller text chunks that can be stored and retrieved independently.

The resulting chunks are assigned document/chunk IDs and passed to the embedding stage.

### 2. Embedding

Each document chunk is converted into a numerical vector using the **`all-MiniLM-L6-v2`** sentence-transformer embedding model.

The generated embeddings, together with their original chunk text and metadata, are stored in a **ChromaDB collection**. This ChromaDB collection acts as the vector store for the RAG pipeline.

The data flow is:

`Documents → Chunks → all-MiniLM-L6-v2 → Embeddings → ChromaDB`

### 3. Retrieval

When a user sends a query, the LangGraph workflow determines whether retrieval is required.

For a question that requires information from the provided documents, the retrieval node searches the ChromaDB vector collection using the query and retrieves the most relevant chunks.

The retrieved chunks are then passed as context to the next stage of the LangGraph workflow.

For a `general_question`, retrieval is skipped and no document sources are returned.

The data flow is:

`User Query → LangGraph Retrieval Node → ChromaDB → Relevant Chunks → Context`

### 4. Generation

The final answer is produced by the generation/final-answer node in the LangGraph workflow.

The node uses the user's query together with the retrieved context and the project's prompt template. The prompt follows the required role–context–task–format–length structure and instructs the system not to use information that is not present in the provided context.

The final response is validated using the Pydantic response schema:

* `answer` — generated answer
* `sources` — document/chunk IDs used for the answer
* `confidence` — confidence score between 0 and 1

### MOCK_LLM Toggle

The `MOCK_LLM` environment variable controls the generation stage.

By default, the project runs in **mock mode**. In mock mode, no external LLM API is called. The application generates the expected response deterministically from the project code and validates it using the Pydantic response model.

When `MOCK_LLM` is changed to use the optional real-LLM mode, the generation stage can use the configured LLM instead of the deterministic mock response. The ingestion, embedding, ChromaDB storage, and retrieval stages remain the same.

Therefore, the `MOCK_LLM` toggle primarily changes the **generation stage**, while the rest of the RAG pipeline continues to operate normally.

### Overall Architecture

```text
                 INGESTION
Documents ──→ Chunking ──→ Document Chunks
                              │
                              ▼
                         EMBEDDING
                    all-MiniLM-L6-v2
                              │
                              ▼
                         ChromaDB
                       Vector Collection
                              ▲
                              │
                         RETRIEVAL
User Query ──→ LangGraph Retrieval Node
                              │
                              ▼
                       Relevant Chunks
                              │
                              ▼
                         GENERATION
                   LangGraph Final Node
                              │
                    ┌─────────┴─────────┐
                    │                   │
               MOCK_LLM=true       Real LLM mode
                    │                   │
                    └─────────┬─────────┘
                              ▼
                     Pydantic Response
                answer + sources + confidence
```

### Complete Data Flow

The complete pipeline is therefore:

**Documents → Chunking → Embedding → ChromaDB → User Query → LangGraph Retrieval → Relevant Context → LangGraph Generation → Pydantic Validation → Final API Response.**
