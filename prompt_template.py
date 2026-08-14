# ============================================================
# TASK 2 - STRUCTURED PROMPT TEMPLATE
# Role - Context - Task - Format - Length
# ============================================================


# ============================================================
# 1. FEW-SHOT EXAMPLE
# ============================================================

few_shot_example = """
Example:

Context:
The company allows customers to return unused products
within 30 days of purchase.

Question:
Can I return an unused product?

Answer:
Yes. You can return an unused product within 30 days of purchase.
"""


# ============================================================
# 2. STRUCTURED PROMPT TEMPLATE
# ============================================================

prompt_template = """
ROLE:
You are a helpful and reliable customer support assistant.
Your job is to answer the user's question using the information
provided in the context.

CONTEXT:
{context}

TASK:
Answer the user's question using the provided context.
Give the most relevant answer based only on the information
available in the context.

FORMAT:
- Give a clear and direct answer.
- Use simple language.
- Use bullet points when multiple points are required.
- If the answer is not available in the context, clearly say:
  "I don't have enough information in the provided context."

LENGTH:
Keep the response concise and within 100 words.

NEGATIVE CONSTRAINTS:
- Do not answer using information that is not present in the
  provided context.
- Do not make up facts or assume missing information.
- Do not use outside knowledge to answer the question.

FEW-SHOT EXAMPLE:
{few_shot_example}

USER QUESTION:
{question}

FINAL ANSWER:
"""


# ============================================================
# 3. FUNCTION TO CREATE THE PROMPT
# ============================================================

def create_prompt(context, question):
    """
    Creates the final structured prompt by inserting
    the retrieved context and user's question.
    """

    prompt = prompt_template.format(
        context=context,
        question=question,
        few_shot_example=few_shot_example
    )

    return prompt


# ============================================================
# 4. TEST THE PROMPT TEMPLATE
# ============================================================

if __name__ == "__main__":

    # Sample context
    sample_context = """
    Our support team is available from Monday to Friday,
    9 AM to 6 PM. Customers can contact support through
    email or phone during these hours.
    """

    # Sample question
    sample_question = "When is customer support available?"

    # Create the prompt
    final_prompt = create_prompt(
        sample_context,
        sample_question
    )

    # Display the prompt
    print("=" * 70)
    print("STRUCTURED PROMPT")
    print("=" * 70)

    print(final_prompt)

    print("=" * 70)
    print("PROMPT TEMPLATE TEST COMPLETED")
    print("=" * 70)