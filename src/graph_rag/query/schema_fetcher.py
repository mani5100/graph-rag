from neo4j import GraphDatabase
from graph_rag.core.config import settings

_schema_cache = None


def fetch_schema() -> dict:
    global _schema_cache
    if _schema_cache:
        print("[SCHEMA] Using cached schema")
        return _schema_cache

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

        # real node labels, skip internal ones
        result = session.run("""
            CALL db.labels() YIELD label
            WHERE NOT label STARTS WITH '_'
            RETURN label
        """)
        schema["node_labels"] = [r["label"] for r in result]

        # real relationship types
        result = session.run("""
            CALL db.relationshipTypes() YIELD relationshipType
            RETURN relationshipType
        """)
        schema["relationship_types"] = [r["relationshipType"] for r in result]

        # sample nodes with their labels
        result = session.run("""
            MATCH (n:__Entity__)
            WHERE n.id IS NOT NULL
            RETURN n.id AS id, labels(n) AS labels
            LIMIT 40
        """)
        schema["sample_nodes"] = []
        for r in result:
            non_internal = [l for l in r["labels"] if not l.startswith("_")]
            schema["sample_nodes"].append({
                "id": r["id"],
                "label": non_internal[0] if non_internal else "Entity"
            })

    driver.close()

    _schema_cache = schema
    print(f"[SCHEMA] Cached — {len(schema['node_labels'])} labels, "
          f"{len(schema['relationship_types'])} rel types, "
          f"{len(schema['sample_nodes'])} sample nodes")

    return schema


def invalidate_cache():
    global _schema_cache
    _schema_cache = None
    print("[SCHEMA] Cache invalidated")