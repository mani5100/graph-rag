from neo4j import GraphDatabase
from graph_rag.core.config import settings
from graph_rag.core.exceptions import Neo4jWriteError


class GraphWriter:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password)
        )
        print("[NEO4J] Connected")

    def write_triplet(self, subject: str, relation: str, obj: str):
        try:
            with self.driver.session() as session:
                session.run(
                    """
                    MERGE (a:Entity {name: $subject})
                    MERGE (b:Entity {name: $object})
                    MERGE (a)-[r:RELATION {type: $relation}]->(b)
                    """,
                    subject=subject,
                    object=obj,
                    relation=relation
                )
        except Exception as e:
            raise Neo4jWriteError(f"Failed to write triplet: {e}")

    def close(self):
        self.driver.close()
        print("[NEO4J] Connection closed")