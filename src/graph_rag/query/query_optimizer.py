import json
import requests
from neo4j import GraphDatabase
from graph_rag.core.config import settings
from graph_rag.core.exceptions import CypherGenerationError, QueryExecutionError

# ─── STEP 1: QUERY ANALYZER ──────────────────────────────
ANALYZE_PROMPT = """You are a query analyzer for a knowledge graph search engine.
Analyze the user's question and return a JSON object with this exact structure:

{{
  "intent": "one of: find_person, find_policy, find_role, find_definition, find_process, general",
  "question_type": "one of: who, what, how, where, why, list",
  "primary_entity": "the main thing being asked about, 1-2 words",
  "keywords": ["3 to 5 keywords directly from the question"],
  "synonyms": ["3 to 5 synonyms or related terms for the primary entity"],
  "root_forms": ["root/singular forms of all keywords and synonyms"]
}}

Rules:
- Ignore company names like Nextbridge, NXB in keywords
- root_forms should strip plurals and suffixes: relationships→relationship, policies→policy, employees→employee
- synonyms should think about HOW the topic might be stored in an HR document
- Return ONLY valid JSON, no explanation

Examples:
Question: what is the policy regarding relationships at work?
{{
  "intent": "find_policy",
  "question_type": "what",
  "primary_entity": "relationship policy",
  "keywords": ["relationship", "policy", "personal"],
  "synonyms": ["romantic", "family", "conflict of interest", "supervision", "dating"],
  "root_forms": ["relationship", "policy", "personal", "romantic", "family", "conflict", "supervision", "date"]
}}

Question: who is the CEO of Nextbridge?
{{
  "intent": "find_role",
  "question_type": "who",
  "primary_entity": "ceo",
  "keywords": ["ceo", "chief executive"],
  "synonyms": ["founder", "director", "leadership", "head"],
  "root_forms": ["ceo", "chief", "executive", "founder", "director", "leader", "head"]
}}

Question: what is the leave policy?
{{
  "intent": "find_policy",
  "question_type": "what",
  "primary_entity": "leave",
  "keywords": ["leave", "policy"],
  "synonyms": ["vacation", "annual leave", "sick leave", "time off", "absence"],
  "root_forms": ["leave", "policy", "vacation", "annual", "sick", "absence", "time"]
}}

Question: {question}
"""


def analyze_query(question: str) -> dict:
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "user", "content": ANALYZE_PROMPT.format(question=question)}],
        "temperature": 0
    }

    try:
        response = requests.post(settings.ollama_url, json=payload, timeout=45)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()

        # clean markdown fences
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        analysis = json.loads(content)
        print(f"[OPTIMIZER] Intent: {analysis.get('intent')} | Entity: {analysis.get('primary_entity')}")
        print(f"[OPTIMIZER] Keywords: {analysis.get('keywords')}")
        print(f"[OPTIMIZER] Synonyms: {analysis.get('synonyms')}")
        print(f"[OPTIMIZER] Root forms: {analysis.get('root_forms')}")
        return analysis

    except Exception as e:
        raise CypherGenerationError(f"Query analysis failed: {e}")


# ─── STEP 2: STRATEGY BUILDER ────────────────────────────
def build_strategies(analysis: dict) -> list[dict]:
    """
    Build multiple Cypher strategies based on analysis.
    Each strategy has a name and a cypher query.
    """
    strategies = []
    root_forms = analysis.get("root_forms", [])
    keywords = analysis.get("keywords", [])
    intent = analysis.get("intent", "general")

    # combine all search terms and deduplicate
    all_terms = list(set(root_forms + keywords))

    if not all_terms:
        strategies.append({
            "name": "fallback_all",
            "cypher": "MATCH (a:Entity)-[r:RELATION]->(b:Entity) RETURN a.name, r.type, b.name LIMIT 50"
        })
        return strategies

    # ── Strategy 1: search in subject node (a.name) ──
    subject_conditions = " OR ".join(
        [f"toLower(a.name) CONTAINS '{term}'" for term in all_terms]
    )
    strategies.append({
        "name": "subject_search",
        "cypher": f"""MATCH (a:Entity)-[r:RELATION]->(b:Entity)
WHERE {subject_conditions}
RETURN a.name, r.type, b.name LIMIT 30"""
    })

    # ── Strategy 2: search in object node (b.name) ──
    object_conditions = " OR ".join(
        [f"toLower(b.name) CONTAINS '{term}'" for term in all_terms]
    )
    strategies.append({
        "name": "object_search",
        "cypher": f"""MATCH (a:Entity)-[r:RELATION]->(b:Entity)
WHERE {object_conditions}
RETURN a.name, r.type, b.name LIMIT 30"""
    })

    # ── Strategy 3: search in relationship type ──
    rel_conditions = " OR ".join(
        [f"toLower(r.type) CONTAINS '{term}'" for term in all_terms]
    )
    strategies.append({
        "name": "relation_search",
        "cypher": f"""MATCH (a:Entity)-[r:RELATION]->(b:Entity)
WHERE {rel_conditions}
RETURN a.name, r.type, b.name LIMIT 30"""
    })

    # ── Strategy 4: intent-specific ──
    if intent == "find_role":
        # for who questions, search b.name only (roles are usually objects)
        role_conditions = " OR ".join(
            [f"toLower(b.name) CONTAINS '{term}'" for term in all_terms]
        )
        strategies.append({
            "name": "role_search",
            "cypher": f"""MATCH (a:Entity)-[r:RELATION]->(b:Entity)
WHERE r.type = 'HAS_ROLE' AND ({role_conditions})
RETURN a.name, r.type, b.name LIMIT 30"""
        })

    elif intent == "find_policy":
        strategies.append({
            "name": "policy_search",
            "cypher": f"""MATCH (a:Entity)-[r:RELATION]->(b:Entity)
WHERE r.type IN ['HAS_POLICY', 'DEFINES', 'INCLUDES', 'APPLIES_TO', 'PROHIBITS']
AND ({subject_conditions} OR {object_conditions})
RETURN a.name, r.type, b.name LIMIT 30"""
        })

    print(f"[OPTIMIZER] Built {len(strategies)} strategies")
    return strategies


# ─── STEP 3: MULTI EXECUTOR ──────────────────────────────
def execute_strategies(strategies: list[dict]) -> list[dict]:
    """Run all strategies and collect results with source tracking."""
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )

    all_results = []
    seen = set()  # for deduplication

    try:
        with driver.session() as session:
            for strategy in strategies:
                try:
                    result = session.run(strategy["cypher"])
                    records = [dict(record) for record in result]
                    print(f"[EXECUTOR] Strategy '{strategy['name']}' → {len(records)} records")

                    for record in records:
                        keys = list(record.keys())
                        if len(keys) >= 3:
                            subject = record.get(keys[0], "")
                            relation = record.get(keys[1], "")
                            obj = record.get(keys[2], "")

                            # deduplicate by triplet signature
                            signature = f"{subject}|{relation}|{obj}"
                            if signature not in seen:
                                seen.add(signature)
                                all_results.append({
                                    "subject": subject,
                                    "relation": relation,
                                    "object": obj,
                                    "source_strategy": strategy["name"]
                                })

                except Exception as e:
                    print(f"[EXECUTOR] Strategy '{strategy['name']}' failed: {e}")
                    continue

    finally:
        driver.close()

    print(f"[EXECUTOR] Total unique records: {len(all_results)}")
    return all_results


# ─── STEP 4: RESULT RANKER ───────────────────────────────
def rank_results(results: list[dict], analysis: dict) -> list[dict]:
    """
    Score each result by how many search terms it matches.
    Higher score = more relevant.
    """
    all_terms = set(
        analysis.get("root_forms", []) +
        analysis.get("keywords", []) +
        analysis.get("synonyms", [])
    )

    # strategy priority scores
    strategy_scores = {
        "role_search": 4,
        "policy_search": 3,
        "subject_search": 2,
        "object_search": 2,
        "relation_search": 1,
        "fallback_all": 0
    }

    for result in results:
        score = 0
        searchable = (
            result["subject"].lower() + " " +
            result["relation"].lower() + " " +
            result["object"].lower()
        )

        # score by term matches
        for term in all_terms:
            if term.lower() in searchable:
                score += 1

        # boost by strategy priority
        score += strategy_scores.get(result["source_strategy"], 0)

        result["score"] = score

    # sort by score descending
    ranked = sorted(results, key=lambda x: x["score"], reverse=True)

    print(f"[RANKER] Top result score: {ranked[0]['score'] if ranked else 0}")
    return ranked[:30]  # return top 30


# ─── MAIN OPTIMIZER FUNCTION ─────────────────────────────
def optimize(question: str, schema: dict) -> list[dict]:
    # 1. analyze
    analysis = analyze_query(question)

    # 2. build strategies
    strategies = build_strategies(analysis)

    # 3. execute all
    results = execute_strategies(strategies)

    if not results:
        return []

    # 4. rank
    ranked = rank_results(results, analysis)

    return ranked