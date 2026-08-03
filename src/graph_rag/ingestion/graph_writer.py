from langchain_community.graphs import Neo4jGraph
from graph_rag.core.config import settings


def write_graph_documents(graph_docs: list) -> None:
    graph = Neo4jGraph(
        url=settings.neo4j_uri,
        username=settings.neo4j_user,
        password=settings.neo4j_password,
    )

    print(f"[WRITER] Writing {len(graph_docs)} graph documents to Neo4j...")

    graph.add_graph_documents(
        graph_docs,
        baseEntityLabel=True,
        include_source=True,
    )

    print("[WRITER] Done.")