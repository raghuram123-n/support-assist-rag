# task4_structured_output.py

import os
import json
from typing import TypedDict, Literal

import chromadb
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field, ValidationError

from langgraph.graph import StateGraph, END


# ============================================================
# 1. MOCK_LLM TOGGLE
# ============================================================

# MOCK_LLM unset or "1" = required mock mode
# MOCK_LLM="0" = optional real LLM mode

MOCK_LLM = os.getenv("MOCK_LLM", "1")


# ============================================================
# 2. PYDANTIC OUTPUT SCHEMA
# ============================================================

class AnswerSchema(BaseModel):
    answer: str = Field(
        ...,
        description="The final answer to the user's question"
    )

    sources: list[str] = Field(
        ...,
        description="IDs of chunks/documents used to answer the question"
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0 and 1"
    )


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# 4. CONNECT TO CHROMADB
# ============================================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)


# IMPORTANT:
# Use the SAME collection name that you used in Task 1.

collection = client.get_collection(
    name="zepto_support"
)


# ============================================================
# 5. LANGGRAPH STATE
# ============================================================

class GraphState(TypedDict, total=False):

    query: str

    intent: str

    retrieved_chunks: list[str]

    retrieved_ids: list[str]

    answer: str

    sources: list[str]

    confidence: float

    structured_output: dict


# ============================================================
# 6. NODE 1 - CLASSIFY INTENT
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

        if any(
            keyword in query_lower
            for keyword in policy_keywords
        ):

            intent = "policy_question"

        else:

            intent = "general_question"

        print("\n[CLASSIFY - MOCK]")
        print("Query :", query)
        print("Intent:", intent)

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
You are an intent classifier for a Zepto customer
support assistant.

Classify the user's query into exactly one category:

policy_question
general_question

Use policy_question when the query is about Zepto policies,
including delivery, returns, refunds, membership,
tracking, cancellation, gift cards, or support hours.

Otherwise use general_question.

User query:
{query}

Return ONLY one of:

policy_question

or

general_question
"""

    response = llm.invoke(prompt)

    intent = response.content.strip().lower()

    if intent not in [
        "policy_question",
        "general_question"
    ]:

        intent = "general_question"

    print("\n[CLASSIFY - REAL LLM]")
    print("Intent:", intent)

    return {
        **state,
        "intent": intent
    }


# ============================================================
# 7. COSINE SIMILARITY
# ============================================================

def cosine_similarity(vec1, vec2):

    dot_product = sum(
        a * b
        for a, b in zip(vec1, vec2)
    )

    magnitude1 = sum(
        a * a
        for a in vec1
    ) ** 0.5

    magnitude2 = sum(
        b * b
        for b in vec2
    ) ** 0.5

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    return dot_product / (
        magnitude1 * magnitude2
    )


# ============================================================
# 8. NODE 2 - RETRIEVE AND ANSWER
# ============================================================

def retrieve_and_answer(
    state: GraphState
) -> GraphState:

    query = state["query"]

    # --------------------------------------------------------
    # EMBED QUERY
    # --------------------------------------------------------

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    # --------------------------------------------------------
    # GET DOCUMENTS, IDS AND EMBEDDINGS
    # --------------------------------------------------------

    results = collection.get(
        include=[
            "documents",
            "embeddings"
        ]
    )

    documents = results["documents"]

    embeddings = results["embeddings"]

    ids = results["ids"]

    # --------------------------------------------------------
    # CALCULATE SIMILARITY
    # --------------------------------------------------------

    scored_chunks = []

    for document, embedding, chunk_id in zip(
        documents,
        embeddings,
        ids
    ):

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        scored_chunks.append(
            (
                similarity,
                document,
                chunk_id
            )
        )

    # --------------------------------------------------------
    # SORT BY SIMILARITY
    # --------------------------------------------------------

    scored_chunks.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # --------------------------------------------------------
    # TOP 3
    # --------------------------------------------------------

    top_3 = scored_chunks[:3]

    retrieved_chunks = [
        item[1]
        for item in top_3
    ]

    retrieved_ids = [
        item[2]
        for item in top_3
    ]

    print("\n[RETRIEVAL]")

    for i, (
        similarity,
        document,
        chunk_id
    ) in enumerate(top_3, start=1):

        print(f"\nChunk {i}")
        print("ID:", chunk_id)
        print(
            "Similarity:",
            round(similarity, 4)
        )
        print(
            "Text:",
            document[:200],
            "..."
        )

    # ========================================================
    # MOCK MODE
    # ========================================================

    if MOCK_LLM != "0":

        if retrieved_chunks:

            top_chunk_snippet = (
                retrieved_chunks[0][:200]
            )

            answer_text = (
                "Based on the retrieved context: "
                + top_chunk_snippet
            )

        else:

            answer_text = (
                "I could not find relevant information "
                "in the Zepto policy corpus."
            )

        # ----------------------------------------------------
        # DETERMINISTIC PYDANTIC OUTPUT
        # ----------------------------------------------------

        structured = AnswerSchema(
            answer=answer_text,
            sources=retrieved_ids,
            confidence=1.0
        )

        print("\n[STRUCTURED OUTPUT - MOCK]")

        print(
            structured.model_dump_json(
                indent=2
            )
        )

        return {
            **state,

            "retrieved_chunks": retrieved_chunks,

            "retrieved_ids": retrieved_ids,

            "answer": structured.answer,

            "sources": structured.sources,

            "confidence": structured.confidence,

            "structured_output":
                structured.model_dump()
        }

    # ========================================================
    # REAL LLM MODE
    # ========================================================

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    context_parts = []

    for chunk_id, chunk in zip(
        retrieved_ids,
        retrieved_chunks
    ):

        context_parts.append(
            f"Chunk ID: {chunk_id}\n{chunk}"
        )

    context = "\n\n".join(context_parts)

    # --------------------------------------------------------
    # FIRST LLM ATTEMPT
    # + 2 ADDITIONAL RETRIES
    # --------------------------------------------------------

    max_attempts = 3

    last_error = None

    for attempt in range(1, max_attempts + 1):

        if attempt == 1:

            prompt = f"""
ROLE:
You are a Zepto customer support assistant.

CONTEXT:
Answer using ONLY the retrieved Zepto policy
chunks below.

{context}

TASK:
Answer the user's question.

USER QUESTION:
{query}

OUTPUT REQUIREMENT:
Return ONLY valid JSON.

The JSON MUST have exactly these fields:

{{
    "answer": "string",
    "sources": ["chunk_id"],
    "confidence": 0.0
}}

RULES:
- answer must be a string.
- sources must contain only IDs from the retrieved chunks.
- confidence must be a number between 0 and 1.
- Do not use information outside the supplied context.
- Do not invent policy information.
"""

        else:

            # ------------------------------------------------
            # CORRECTIVE RETRY INSTRUCTION
            # ------------------------------------------------

            prompt = f"""
Your previous response failed Pydantic validation.

Generate a corrected response.

ROLE:
You are a Zepto customer support assistant.

CONTEXT:
{context}

USER QUESTION:
{query}

Return ONLY valid JSON with exactly:

{{
    "answer": "string",
    "sources": ["chunk_id"],
    "confidence": 0.0
}}

IMPORTANT:
- answer must be a string.
- sources must be a JSON list of strings.
- sources must use only these retrieved IDs:

{retrieved_ids}

- confidence must be a number between 0 and 1.
- Do not add markdown.
- Do not add explanations outside the JSON.
- Do not use information outside the supplied context.

This is validation retry {attempt - 1}.
"""

        try:

            response = llm.invoke(prompt)

            raw_output = response.content.strip()

            print(
                f"\n[LLM ATTEMPT {attempt}]"
            )

            print(raw_output)

            # ------------------------------------------------
            # PARSE JSON
            # ------------------------------------------------

            parsed_json = json.loads(
                raw_output
            )

            # ------------------------------------------------
            # PYDANTIC VALIDATION
            # ------------------------------------------------

            structured = AnswerSchema.model_validate(
                parsed_json
            )

            print(
                f"\n[VALIDATION SUCCESS - "
                f"ATTEMPT {attempt}]"
            )

            print(
                structured.model_dump_json(
                    indent=2
                )
            )

            return {
                **state,

                "retrieved_chunks":
                    retrieved_chunks,

                "retrieved_ids":
                    retrieved_ids,

                "answer":
                    structured.answer,

                "sources":
                    structured.sources,

                "confidence":
                    structured.confidence,

                "structured_output":
                    structured.model_dump()
            }

        except (
            json.JSONDecodeError,
            ValidationError,
            Exception
        ) as error:

            last_error = error

            print(
                f"\n[VALIDATION FAILED - "
                f"ATTEMPT {attempt}]"
            )

            print(error)

    # ========================================================
    # ALL 3 ATTEMPTS FAILED
    # ========================================================

    error_response = AnswerSchema(
        answer=(
            "ERROR: The LLM response could not be "
            "validated against the required output schema "
            "after 3 attempts."
        ),
        sources=[],
        confidence=0.0
    )

    print(
        "\n[FINAL VALIDATION ERROR]"
    )

    print(
        error_response.model_dump_json(
            indent=2
        )
    )

    return {
        **state,

        "retrieved_chunks":
            retrieved_chunks,

        "retrieved_ids":
            retrieved_ids,

        "answer":
            error_response.answer,

        "sources":
            error_response.sources,

        "confidence":
            error_response.confidence,

        "structured_output":
            error_response.model_dump()
    }


# ============================================================
# 9. NODE 3 - DIRECT ANSWER
# ============================================================

def direct_answer(
    state: GraphState
) -> GraphState:

    query = state["query"]

    # ========================================================
    # MOCK MODE
    # ========================================================

    if MOCK_LLM != "0":

        answer_text = (
            "I can only answer questions about "
            "Zepto policies right now."
        )

        # ----------------------------------------------------
        # DETERMINISTIC STRUCTURED OUTPUT
        # ----------------------------------------------------

        structured = AnswerSchema(
            answer=answer_text,
            sources=[],
            confidence=1.0
        )

        print(
            "\n[DIRECT ANSWER - MOCK]"
        )

        print(
            structured.model_dump_json(
                indent=2
            )
        )

        return {
            **state,

            "answer": structured.answer,

            "sources": structured.sources,

            "confidence": structured.confidence,

            "structured_output":
                structured.model_dump()
        }

    # ========================================================
    # REAL LLM MODE
    # ========================================================

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    max_attempts = 3

    for attempt in range(
        1,
        max_attempts + 1
    ):

        if attempt == 1:

            prompt = f"""
ROLE:
You are a helpful Zepto customer support assistant.

TASK:
Answer the user's question directly.

USER QUESTION:
{query}

OUTPUT REQUIREMENT:
Return ONLY valid JSON with exactly these fields:

{{
    "answer": "string",
    "sources": [],
    "confidence": 0.0
}}

RULES:
- sources must be an empty list because this
  is a general question.
- confidence must be between 0 and 1.
- Return valid JSON only.
"""

        else:

            prompt = f"""
Your previous response failed validation.

Correct it and return ONLY valid JSON.

USER QUESTION:
{query}

Required schema:

{{
    "answer": "string",
    "sources": [],
    "confidence": 0.0
}}

IMPORTANT:
- sources MUST be []
- confidence MUST be between 0 and 1
- Do not use markdown.
- Do not add text outside the JSON.

Validation retry {attempt - 1}.
"""

        try:

            response = llm.invoke(
                prompt
            )

            raw_output = (
                response.content.strip()
            )

            print(
                f"\n[DIRECT LLM ATTEMPT "
                f"{attempt}]"
            )

            print(raw_output)

            parsed_json = json.loads(
                raw_output
            )

            structured = AnswerSchema.model_validate(
                parsed_json
            )

            print(
                "\n[DIRECT VALIDATION SUCCESS]"
            )

            return {
                **state,

                "answer":
                    structured.answer,

                "sources":
                    structured.sources,

                "confidence":
                    structured.confidence,

                "structured_output":
                    structured.model_dump()
            }

        except (
            json.JSONDecodeError,
            ValidationError,
            Exception
        ) as error:

            print(
                f"\n[DIRECT VALIDATION FAILED "
                f"- ATTEMPT {attempt}]"
            )

            print(error)

    # ========================================================
    # FINAL ERROR
    # ========================================================

    error_response = AnswerSchema(
        answer=(
            "ERROR: The LLM response could not be "
            "validated against the required output "
            "schema after 3 attempts."
        ),
        sources=[],
        confidence=0.0
    )

    return {
        **state,

        "answer":
            error_response.answer,

        "sources":
            error_response.sources,

        "confidence":
            error_response.confidence,

        "structured_output":
            error_response.model_dump()
    }


# ============================================================
# 10. CONDITIONAL ROUTER
# ============================================================

def route_by_intent(
    state: GraphState
) -> Literal[
    "retrieve_and_answer",
    "direct_answer"
]:

    if state["intent"] == "policy_question":

        return "retrieve_and_answer"

    return "direct_answer"


# ============================================================
# 11. BUILD LANGGRAPH
# ============================================================

builder = StateGraph(
    GraphState
)


# ============================================================
# ADD NODES
# ============================================================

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
# START NODE
# ============================================================

builder.set_entry_point(
    "classify_intent"
)


# ============================================================
# CONDITIONAL EDGE
# ============================================================

builder.add_conditional_edges(
    "classify_intent",
    route_by_intent,
    {
        "retrieve_and_answer":
            "retrieve_and_answer",

        "direct_answer":
            "direct_answer"
    }
)


# ============================================================
# END EDGES
# ============================================================

builder.add_edge(
    "retrieve_and_answer",
    END
)

builder.add_edge(
    "direct_answer",
    END
)


# ============================================================
# COMPILE GRAPH
# ============================================================

graph = builder.compile()


# ============================================================
# 12. RUN FUNCTION
# ============================================================

def ask_zepto(
    query: str
):

    initial_state: GraphState = {
        "query": query
    }

    result = graph.invoke(
        initial_state
    )

    return result


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ZEPTO POLICY SUPPORT ASSISTANT")
    print("TASK 4 - STRUCTURED OUTPUT")
    print("=" * 60)

    print(
        f"MOCK_LLM = {MOCK_LLM}"
    )

    print(
        "\nType 'exit' to stop."
    )

    while True:

        user_query = input(
            "\nEnter your question: "
        )

        if user_query.lower() == "exit":

            print(
                "\nExiting..."
            )

            break

        if not user_query.strip():

            print(
                "Please enter a question."
            )

            continue

        result = ask_zepto(
            user_query
        )

        print("\n")
        print("=" * 60)
        print("FINAL STRUCTURED JSON")
        print("=" * 60)

        print(
            json.dumps(
                result["structured_output"],
                indent=2
            )
        )

        print("=" * 60)