import json
import requests
from graph_rag.core.config import settings
from graph_rag.core.exceptions import ExtractionError

EXTRACTION_PROMPT = """You are a knowledge graph extractor.
From the text below, extract factual triplets in this exact JSON format:

[
  {{"subject": "Entity A", "relation": "RELATION_NAME", "object": "Entity B"}},
  ...
]

Rules:
- Subject and object are entities (people, roles, teams, policies, benefits, departments)
- Relation is uppercase snake_case (e.g. REPORTS_TO, HAS_POLICY, BELONGS_TO, DEFINES)
- Only extract clear factual relationships
- Return ONLY the JSON array, no explanation

Text:
{text}
"""


def extract_triplets(chunk_text: str) -> list:
    payload = {
        "model": settings.ollama_model,
        "messages": [
            {
                "role": "user",
                "content": EXTRACTION_PROMPT.format(text=chunk_text)
            }
        ],
        "temperature": 0
    }

    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=120)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()

        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        return json.loads(content)

    except Exception as e:
        raise ExtractionError(f"Triplet extraction failed: {e}")