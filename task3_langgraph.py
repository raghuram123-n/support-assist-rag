# task3_langgraph.py

import os
from typing import TypedDict, Literal

import chromadb
from sentence_transformers import SentenceTransformer
from langgraph.graph import StateGraph, END


# ============================================================
# 1. MOCK_LLM TOGGLE
# ============================================================
# MOCK_LLM unset or "1"  -> graded mock mode
# MOCK_LLM="0"            -> optional real LLM mode

MOCK_LLM = os.getenv("MOCK_LLM", "1")


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# 3. CONNECT TO CHROMADB
# ============================================================

# This should point to the same ChromaDB used in Task 1.
client = chromadb.PersistentClient(path="./chroma_db")


# IMPORTANT:
# Change this name ONLY if you used a different collection name
# in Task 1.

collection = client.get_collection(name="zepto_support")


# ============================================================
# 4. LANGGRAPH STATE
# ============================================================

class GraphState(TypedDict, total=False):
    query: str
    intent: str
    retrieved_chunks: list[str]
    answer: str


# ============================================================
# 5. NODE 1 - CLASSIFY INTENT
# ============================================================

def classify_intent(state: GraphState) -> GraphState:

    query = state["query"]

    # --------------------------------------------------------
    # MOCK MODE
    # --------------------------------------------------------
    if MOCK_LLM != "0":

        query_lower = query.lower()

        policy_keywords = [
            "delivery",
            "return",
            "refund",
            "membership",
            "tracking",
            "cancel",
            "gift card",
            "support hours"
        ]

        # Keyword heuristic
        if any(keyword in query_lower for keyword in policy_keywords):
            intent = "policy_question"
        else:
            intent = "general_question"

        print(f"\n[CLASSIFY - MOCK]")
        print(f"Query  : {query}")
        print(f"Intent : {intent}")

        return {
            **state,
            "intent": intent
        }

    # --------------------------------------------------------
    # OPTIONAL REAL LLM MODE
    # --------------------------------------------------------

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
You are an intent classifier for a Zepto customer support assistant.

Classify the user's query into exactly one of these categories:

policy_question
general_question

Use policy_question when the query is about Zepto policies such as:
- delivery
- returns
- refunds
- membership
- tracking
- cancellation
- gift cards
- support hours

Otherwise classify it as general_question.

User query:
{query}

Return ONLY:
policy_question
or
general_question
"""

    response = llm.invoke(prompt)

    intent = response.content.strip().lower()

    if intent not in ["policy_question", "general_question"]:
        intent = "general_question"

    print(f"\n[CLASSIFY - REAL LLM]")
    print(f"Query  : {query}")
    print(f"Intent : {intent}")

    return {
        **state,
        "intent": intent
    }


# ============================================================
# 6. COSINE SIMILARITY FUNCTION
# ============================================================

def cosine_similarity(vec1, vec2):

    dot_product = sum(a * b for a, b in zip(vec1, vec2))

    magnitude1 = sum(a * a for a in vec1) ** 0.5
    magnitude2 = sum(b * b for b in vec2) ** 0.5

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    return dot_product / (magnitude1 * magnitude2)


# ============================================================
# 7. NODE 2 - RETRIEVE AND ANSWER
# ============================================================

def retrieve_and_answer(state: GraphState) -> GraphState:

    query = state["query"]

    # --------------------------------------------------------
    # EMBED QUERY
    # --------------------------------------------------------

    query_embedding = embedding_model.encode(query).tolist()

    # --------------------------------------------------------
    # GET DOCUMENTS + EMBEDDINGS FROM CHROMADB
    # --------------------------------------------------------

    results = collection.get(
        include=["documents", "embeddings"]
    )

    documents = results["documents"]
    embeddings = results["embeddings"]

    # --------------------------------------------------------
    # CALCULATE COSINE SIMILARITY
    # --------------------------------------------------------

    scored_chunks = []

    for document, embedding in zip(documents, embeddings):

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        scored_chunks.append(
            (similarity, document)
        )

    # --------------------------------------------------------
    # SORT BY HIGHEST SIMILARITY
    # --------------------------------------------------------

    scored_chunks.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # --------------------------------------------------------
    # TOP 3 CHUNKS
    # --------------------------------------------------------

    top_3 = scored_chunks[:3]

    retrieved_chunks = [
        document
        for similarity, document in top_3
    ]

    # Print retrieval information
    print("\n[RETRIEVAL]")

    for i, (similarity, document) in enumerate(top_3, start=1):

        print(f"\nChunk {i}")
        print(f"Cosine similarity: {similarity:.4f}")
        print(f"{document[:200]}...")

    # --------------------------------------------------------
    # MOCK MODE - REQUIRED GRADED BASELINE
    # --------------------------------------------------------

    if MOCK_LLM != "0":

        if retrieved_chunks:

            top_chunk_snippet = retrieved_chunks[0][:200]

            answer = (
                f"Based on the retrieved context: "
                f"{top_chunk_snippet}"
            )

        else:

            answer = (
                "I could not find relevant information "
                "in the Zepto policy corpus."
            )

        print("\n[ANSWER - MOCK]")
        print(answer)

        return {
            **state,
            "retrieved_chunks": retrieved_chunks,
            "answer": answer
        }

    # --------------------------------------------------------
    # OPTIONAL REAL LLM MODE
    # --------------------------------------------------------

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # --------------------------------------------------------
    # STRUCTURED PROMPT
    # --------------------------------------------------------
    # This follows the role-context-task-format-length structure
    # from Task 2.

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
ROLE:
You are a Zepto customer support assistant.

CONTEXT:
Use ONLY the following retrieved Zepto policy information:

{context}

TASK:
Answer the user's question using only the provided context.

IMPORTANT NEGATIVE CONSTRAINT:
Do not use outside knowledge.
Do not invent policy information.
If the answer is not present in the retrieved context,
say that the information is not available in the provided
Zepto policy context.

FORMAT:
Give a clear and concise answer in plain English.

LENGTH:
Keep the answer within 3-5 sentences.

FEW-SHOT EXAMPLE:

Example question:
What is the refund policy?

Example answer:
Based on the provided Zepto policy context, the refund
details depend on the conditions stated in the policy.
Please follow the applicable refund procedure described
in the retrieved policy.

USER QUESTION:
{query}
"""

    response = llm.invoke(prompt)

    answer = response.content

    print("\n[ANSWER - REAL LLM]")
    print(answer)

    return {
        **state,
        "retrieved_chunks": retrieved_chunks,
        "answer": answer
    }


# ============================================================
# 8. NODE 3 - DIRECT ANSWER
# ============================================================

def direct_answer(state: GraphState) -> GraphState:

    query = state["query"]

    # --------------------------------------------------------
    # MOCK MODE - REQUIRED GRADED BASELINE
    # --------------------------------------------------------

    if MOCK_LLM != "0":

        answer = (
            "I can only answer questions about Zepto support "
            "right now."
        )

        print("\n[DIRECT ANSWER - MOCK]")
        print(answer)

        return {
            **state,
            "answer": answer
        }

    # --------------------------------------------------------
    # OPTIONAL REAL LLM MODE
    # --------------------------------------------------------

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
ROLE:
You are a helpful Zepto customer support assistant.

CONTEXT:
The user's query has been classified as a general question,
so no Zepto policy retrieval was performed.

TASK:
Answer the user's question directly.

FORMAT:
Give a concise and helpful answer.

LENGTH:
Keep the answer within 3-5 sentences.

NEGATIVE CONSTRAINT:
Do not pretend that information is present in a Zepto policy
when no policy context was retrieved.

USER QUESTION:
{query}
"""

    response = llm.invoke(prompt)

    answer = response.content

    print("\n[DIRECT ANSWER - REAL LLM]")
    print(answer)

    return {
        **state,
        "answer": answer
    }


# ============================================================
# 9. CONDITIONAL ROUTER
# ============================================================

def route_by_intent(
    state: GraphState
) -> Literal["retrieve_and_answer", "direct_answer"]:

    if state["intent"] == "policy_question":

        return "retrieve_and_answer"

    return "direct_answer"


# ============================================================
# 10. BUILD LANGGRAPH STATEGRAPH
# ============================================================

builder = StateGraph(GraphState)


# ------------------------------------------------------------
# ADD THE 3 REQUIRED NODES
# ------------------------------------------------------------

builder.add_node(
    "classify_intent",
    classify_intent
)

builder.add_node(
    "retrieve_and_answer",
    retrieve_and_answer
)

builder.add_node(
    "direct_answer",
    direct_answer
)


# ============================================================
# 11. DEFINE GRAPH EDGES
# ============================================================

# Start -> classify
builder.set_entry_point("classify_intent")


# ------------------------------------------------------------
# CONDITIONAL EDGE
# ------------------------------------------------------------
# classify_intent determines which node should execute.

builder.add_conditional_edges(
    "classify_intent",
    route_by_intent,
    {
        "retrieve_and_answer": "retrieve_and_answer",
        "direct_answer": "direct_answer"
    }
)


# ------------------------------------------------------------
# BOTH ANSWER NODES -> END
# ------------------------------------------------------------

builder.add_edge(
    "retrieve_and_answer",
    END
)

builder.add_edge(
    "direct_answer",
    END
)


# ============================================================
# 12. COMPILE GRAPH
# ============================================================

graph = builder.compile()


# ============================================================
# 13. FUNCTION TO RUN THE ASSISTANT
# ============================================================

def ask_zepto(query: str):

    initial_state: GraphState = {
        "query": query
    }

    result = graph.invoke(initial_state)

    return result


# ============================================================
# 14. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ZEpto POLICY SUPPORT ASSISTANT")
    print("=" * 60)

    print(f"MOCK_LLM = {MOCK_LLM}")

    print("\nType 'exit' to stop.")

    while True:

        user_query = input("\nEnter your question: ")

        if user_query.lower() == "exit":
            print("\nExiting...")
            break

        if not user_query.strip():
            print("Please enter a question.")
            continue

        result = ask_zepto(user_query)

        print("\n" + "=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(result["answer"])
        print("=" * 60)