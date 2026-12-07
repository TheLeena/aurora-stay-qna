# ===== Cell 40 =====

from langchain_openai import ChatOpenAI
import os
import re

# Property codes and the words staff may use for each property
PROPERTY_KEYS = {
    "ASH-ATL": ["ASH-ATL", "Atlanta", "Midtown"],
    "ASH-BOS": ["ASH-BOS", "Boston", "Harbor"],
    "ASH-CHI": ["ASH-CHI", "Chicago", "Loop"],
    "ASH-DEN": ["ASH-DEN", "Denver", "Union"],
    "ASH-MIA": ["ASH-MIA", "Miami", "Brickell"],
    "ASH-SEA": ["ASH-SEA", "Seattle", "Pike"],
}

def properties_in(query):
    return [code for code, words in PROPERTY_KEYS.items()
            if any(re.search(rf"\b{re.escape(w)}\b", query, re.IGNORECASE) for w in words)]

# Retrieve the top-k relevant chunks, plus the best chunk for each property named in the query
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    ranked = vectorstore.similarity_search(query, k=vectorstore.index.ntotal)  # all chunks, best first
    results = ranked[:k]
    for code in properties_in(query):
        if not any(code in r.page_content for r in results):
            match = next((d for d in ranked[k:] if code in d.page_content), None)
            if match:
                results.append(match)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions using AuroraStay hotel policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exceptions, deadlines, fees, amounts, or property-specific details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, times, deadlines, refund rules, property names, or policy conditions.
    10. If only part of the question is supported, answer that part and clearly state which part the policy documents do not cover.
        If nothing relevant is found, say: "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
