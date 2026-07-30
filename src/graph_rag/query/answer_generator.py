import requests
from graph_rag.core.config import settings
from graph_rag.core.exceptions import AnswerGenerationError

ANSWER_PROMPT = """You are a helpful assistant.

A user asked: {question}

We queried a knowledge graph and got these results:
{results}

Based only on the results above, give a clear and concise answer to the user's question.
If results are empty, say that no information was found in the knowledge graph.
"""


def generate_answer(question: str, results: list) -> str:
    if not results:
        return "No information found in the knowledge graph for your question."

    formatted_results = "\n".join(str(r) for r in results)

    prompt = ANSWER_PROMPT.format(
        question=question,
        results=formatted_results
    )

    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0
    }

    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    except Exception as e:
        raise AnswerGenerationError(f"Answer generation failed: {e}")