from neo4j import GraphDatabase
from graph_rag.core.config import settings
from graph_rag.core.exceptions import QueryExecutionError


def execute_query(cypher: str) -> list:
    if not cypher:
        return []

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )

    try:
        with driver.session() as session:
            result = session.run(cypher)
            records = [dict(record) for record in result]
            print(f"[EXECUTOR] {len(records)} records returned")
            return records

    except Exception as e:
        raise QueryExecutionError(f"Query execution failed: {e}")

    finally:
        driver.close()