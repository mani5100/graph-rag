from neo4j import GraphDatabase
from graph_rag.core.config import settings

_schema_cache = None

def fetch_schema() -> dict:
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )

    schema = {
        "node_labels": [],
        "relationship_types": [],
        "sample_nodes": []
    }

    with driver.session() as session:
        result = session.run("MATCH (n) RETURN DISTINCT labels(n) AS labels LIMIT 100")
        labels = set()
        for record in result:
            for label in record["labels"]:
                labels.add(label)
        schema["node_labels"] = list(labels)

        result = session.run(
            "MATCH ()-[r:RELATION]->() RETURN DISTINCT r.type AS rel_type LIMIT 100"
        )
        schema["relationship_types"] = [record["rel_type"] for record in result]

        result = session.run("MATCH (n:Entity) RETURN n.name AS name LIMIT 30")
        schema["sample_nodes"] = [record["name"] for record in result]

    driver.close()
    schema_cache = schema
    print(f"[SCHEMA] Cached — {len(schema['node_labels'])} labels, "
          f"{len(schema['relationship_types'])} unique rel types")
    
    return schema

def invalidate_cache():
    """Call this after new ingestion so schema is refreshed."""
    global _schema_cache
    _schema_cache = None
    print("[SCHEMA] Cache invalidated")