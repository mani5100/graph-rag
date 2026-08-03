import requests
from graph_rag.core.config import settings
from graph_rag.core.exceptions import AnswerGenerationError

ANSWER_PROMPT = """You are a helpful HR assistant answering questions about a company's documents.
You are given a set of knowledge graph facts as context.
Use these facts to write a detailed, well-structured answer.
Elaborate on each point — do not just list facts, explain them.
Use bullet points or sections where appropriate.
If multiple aspects of the topic are covered, address each one.

Facts:
{results}

Question: {question}
Answer:"""

def format_results(results: list[dict]) -> str:
    lines = []
    for r in results:
        relation_text = r["relation"].replace("_", " ").lower()
        lines.append(f"- {r['subject']} {relation_text} {r['object']}")
    return "\n".join(lines)


def generate_answer(question: str, results: list[dict]) -> str:
    if not results:
        return "No information found in the knowledge graph for your question."

    formatted = format_results(results)
    print(f"[ANSWER] Sending {len(results)} ranked facts to LLM")

    prompt = ANSWER_PROMPT.format(question=question, results=formatted)

    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0
    }

    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    except Exception as e:
        raise AnswerGenerationError(f"Answer generation failed: {e}")