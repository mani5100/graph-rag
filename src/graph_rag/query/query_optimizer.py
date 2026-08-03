import json
import requests
from neo4j import GraphDatabase
from graph_rag.core.config import settings
from graph_rag.core.exceptions import CypherGenerationError, QueryExecutionError

# ─── STEP 1: QUERY ANALYZER ──────────────────────────────────────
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

        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        analysis = json.loads(content)
        print(f"[OPTIMIZER] Intent: {analysis.get('intent')} | Entity: {analysis.get('primary_entity')}")
        print(f"[OPTIMIZER] Root forms: {analysis.get('root_forms')}")
        return analysis

    except Exception as e:
        raise CypherGenerationError(f"Query analysis failed: {e}")


# ─── STEP 2: STRATEGY BUILDER ────────────────────────────────────
def build_strategies(analysis: dict, schema: dict) -> list[dict]:
    strategies = []
    root_forms = analysis.get("root_forms", [])
    keywords = analysis.get("keywords", [])
    intent = analysis.get("intent", "general")

    all_terms = list(set(root_forms + keywords))

    if not all_terms:
        strategies.append({
            "name": "fallback_all",
            "cypher": "MATCH (a)-[r]->(b) RETURN a.id, type(r), b.id LIMIT 50"
        })
        return strategies

    # find matching rel types from real schema
    matching_rel_types = [
        rel for rel in schema["relationship_types"]
        if any(term in rel.lower() for term in all_terms)
    ]
    print(f"[OPTIMIZER] Matching rel types from schema: {matching_rel_types[:10]}")

    # WHERE conditions using id instead of name
    subject_conditions = " OR ".join(
        [f"toLower(a.id) CONTAINS '{term}'" for term in all_terms]
    )
    object_conditions = " OR ".join(
        [f"toLower(b.id) CONTAINS '{term}'" for term in all_terms]
    )

    # ── Strategy 1: subject search ──
    strategies.append({
        "name": "subject_search",
        "cypher": f"""MATCH (a)-[r]->(b)
WHERE {subject_conditions}
RETURN a.id, type(r), b.id LIMIT 30"""
    })

    # ── Strategy 2: object search ──
    strategies.append({
        "name": "object_search",
        "cypher": f"""MATCH (a)-[r]->(b)
WHERE {object_conditions}
RETURN a.id, type(r), b.id LIMIT 30"""
    })

    # ── Strategy 3: relation type search ──
    if matching_rel_types:
        safe_rels = [r.replace("'", "\\'") for r in matching_rel_types[:20]]
        rel_list = ", ".join([f"'{r}'" for r in safe_rels])
        strategies.append({
            "name": "relation_type_search",
            "cypher": f"""MATCH (a)-[r]->(b)
WHERE type(r) IN [{rel_list}]
RETURN a.id, type(r), b.id LIMIT 30"""
        })

    # ── Strategy 4: intent specific ──
    if intent == "find_role":
        strategies.append({
            "name": "role_search",
            "cypher": f"""MATCH (a)-[r]->(b)
WHERE type(r) = 'HAS_ROLE' AND ({object_conditions})
RETURN a.id, type(r), b.id LIMIT 30"""
        })

    elif intent == "find_policy":
        policy_rels = [
            r for r in schema["relationship_types"]
            if any(x in r for x in ["POLICY", "DEFINES", "INCLUDES", "APPLIES", "PROHIBIT"])
        ]
        if policy_rels:
            safe_rels = [r.replace("'", "\\'") for r in policy_rels[:20]]
            rel_list = ", ".join([f"'{r}'" for r in safe_rels])
            strategies.append({
                "name": "policy_search",
                "cypher": f"""MATCH (a)-[r]->(b)
WHERE type(r) IN [{rel_list}]
AND ({subject_conditions} OR {object_conditions})
RETURN a.id, type(r), b.id LIMIT 30"""
            })

    print(f"[OPTIMIZER] Built {len(strategies)} strategies")
    return strategies

# ─── STEP 3: MULTI EXECUTOR ──────────────────────────────────────
def execute_strategies(strategies: list[dict]) -> list[dict]:
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )

    all_results = []
    seen = set()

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


# ─── STEP 4: RESULT RANKER ───────────────────────────────────────
def rank_results(results: list[dict], analysis: dict) -> list[dict]:
    all_terms = set(
        analysis.get("root_forms", []) +
        analysis.get("keywords", []) +
        analysis.get("synonyms", [])
    )

    strategy_scores = {
        "role_search": 4,
        "policy_search": 3,
        "relation_type_search": 3,
        "subject_search": 2,
        "object_search": 2,
        "fallback_all": 0
    }

    HIGH_SIGNAL_RELS = {"REPORTS_TO", "HAS_ROLE", "MANAGES", "LEADS", "IS_CEO_OF"}

    for result in results:
        score = 0

        searchable = (
            str(result["subject"]).lower() + " " +
            str(result["relation"]).lower() + " " +
            str(result["object"]).lower()
        )

        for term in all_terms:
            if term.lower() in searchable:
                score += 1

        score += strategy_scores.get(result["source_strategy"], 0)

        # boost high-signal relationship types
        if result["relation"] in HIGH_SIGNAL_RELS:
            score += 3

        result["score"] = score

    ranked = sorted(results, key=lambda x: x["score"], reverse=True)
    print(f"[RANKER] Top result score: {ranked[0]['score'] if ranked else 0}")
    return ranked[:30]


# ─── MAIN OPTIMIZER FUNCTION ─────────────────────────────────────
def optimize(question: str, schema: dict) -> list[dict]:
    analysis = analyze_query(question)
    strategies = build_strategies(analysis, schema)
    results = execute_strategies(strategies)

    if not results:
        return []

    ranked = rank_results(results, analysis)
    return ranked