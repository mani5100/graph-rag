import requests
from graph_rag.core.config import settings
from graph_rag.core.exceptions import CypherGenerationError

CYPHER_PROMPT = """You are a Neo4j Cypher expert.

Graph Schema:
- All nodes have label: Entity
- All nodes have property: name
- All relationships have label: RELATION
- All relationships have property: type (the actual relationship name)

Available relationship types:
{relationship_types}

Sample entity names in the graph:
{sample_nodes}

Rules for writing Cypher:
- Always use MATCH (a:Entity)-[r:RELATION]->(b:Entity)
- Filter relationships using WHERE r.type = 'RELATION_NAME'
- NEVER use exact name match like {{name: 'X'}} — always use toLower(a.name) CONTAINS toLower('keyword')
- For general or vague questions return all: MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name, r.type, b.name LIMIT 50
- Return ONLY the Cypher query, no explanation, no markdown fences

Examples:
Question: what is verbal harassment?
Cypher: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(a.name) CONTAINS 'verbal' RETURN a.name, r.type, b.name

Question: who reports to the manager?
Cypher: MATCH (a:Entity)-[r:RELATION]->(b:Entity) WHERE toLower(b.name) CONTAINS 'manager' AND r.type = 'REPORTS_TO' RETURN a.name, r.type, b.name

User question: {question}

Cypher query:"""


def generate_cypher(question: str, schema: dict) -> str:
    prompt = CYPHER_PROMPT.format(
        relationship_types="\n".join(f"- {r}" for r in schema["relationship_types"]),
        sample_nodes=", ".join(schema["sample_nodes"]),
        question=question
    )

    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0
    }

    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=60)
        response.raise_for_status()
        cypher = response.json()["choices"][0]["message"]["content"].strip()

        if cypher.startswith("```"):
            cypher = cypher.split("```")[1]
            if cypher.startswith("cypher") or cypher.startswith("sql"):
                cypher = cypher.split("\n", 1)[1]

        print(f"[CYPHER] Generated: {cypher}")
        return cypher.strip()

    except Exception as e:
        raise CypherGenerationError(f"Cypher generation failed: {e}")