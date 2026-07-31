import requests
from graph_rag.core.config import settings
from graph_rag.core.exceptions import CypherGenerationError

# LLM only extracts the keyword — nothing else
KEYWORD_PROMPT = """Extract the single most important search keyword from the user's question.
Return ONLY the keyword, one or two words maximum, no explanation, no punctuation.
Ignore company names like Nextbridge, NXB etc.

Examples:
Question: who is the CEO of Nextbridge?      → ceo
Question: who is the CTO of Nextbridge?      → chief technology officer
Question: what is verbal harassment?          → verbal harassment
Question: what is the leave policy?           → leave
Question: who do employees report to?         → reports to
Question: what actions are prohibited?        → prohibited
Question: what is this document about?        → general

Question: {question} →"""


def extract_keyword(question: str) -> str:
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": KEYWORD_PROMPT.format(question=question)}],
        "temperature": 0
    }
    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=30)
        response.raise_for_status()
        keyword = response.json()["choices"][0]["message"]["content"].strip().lower()
        print(f"[KEYWORD] Extracted: '{keyword}'")
        return keyword
    except Exception as e:
        raise CypherGenerationError(f"Keyword extraction failed: {e}")


def build_cypher(keyword: str) -> str:
    # general question — return everything
    if keyword == "general" or len(keyword) < 3:
        cypher = """
        MATCH (a:Entity)-[r:RELATION]->(b:Entity)
        RETURN a.name, r.type, b.name
        LIMIT 50
        """
        print(f"[CYPHER] General query")
        return cypher.strip()

    # programmatically build — search keyword in EITHER a.name OR b.name
    cypher = f"""
    MATCH (a:Entity)-[r:RELATION]->(b:Entity)
    WHERE toLower(a.name) CONTAINS '{keyword}'
       OR toLower(b.name) CONTAINS '{keyword}'
    RETURN a.name, r.type, b.name
    LIMIT 50
    """
    print(f"[CYPHER] Built: {cypher.strip()}")
    return cypher.strip()


def generate_cypher(question: str, schema: dict) -> str:
    keyword = extract_keyword(question)
    return build_cypher(keyword)