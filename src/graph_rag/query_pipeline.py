import requests
from graph_rag.core.config import settings
from graph_rag.query.schema_fetcher import fetch_schema
from graph_rag.query.query_optimizer import optimize
from graph_rag.query.answer_generator import generate_answer

INTENT_PROMPT = """You are a query classifier.
Decide if the user's question is relevant to a company document (HR policy, harassment policy, employee handbook, workplace rules, company roles, employees, policies, services).
The company name is Nextbridge, also known as NXB or NextBridge Ltd.
Reply with only one word: YES or NO
Question: {question}"""


def is_relevant(question: str) -> bool:
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": INTENT_PROMPT.format(question=question)}],
        "temperature": 0
    }
    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=30)
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"].strip().upper()
        print(f"[INTENT] {answer}")
        return answer.startswith("YES")
    except Exception as e:
        print(f"[INTENT ERROR] {e} — defaulting to YES")
        return True


def ask(question: str) -> str:
    print(f"\n[QUERY] Question: {question}")

    if not is_relevant(question):
        return "I can only answer questions related to the company documents loaded into the knowledge graph."

    schema = fetch_schema()
    ranked_results = optimize(question, schema)
    answer = generate_answer(question, ranked_results)

    return answer