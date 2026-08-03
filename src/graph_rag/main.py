import sys
import time
from graph_rag.ingestion.loader import load_documents
from graph_rag.ingestion.splitter import split_documents
from graph_rag.ingestion.extractor import extract_graph_documents
from graph_rag.ingestion.graph_writer import write_graph_documents
from graph_rag.query.schema_fetcher import invalidate_cache
from graph_rag.query_pipeline import ask


from graph_rag.deduplication import deduplicate

def ingest():
    docs = load_documents()
    if not docs:
        return

    chunks = split_documents(docs)
    graph_docs = extract_graph_documents(chunks)
    write_graph_documents(graph_docs)
    deduplicate()           # ← new step
    invalidate_cache()

    print(f"\n[DONE] {len(graph_docs)} graph documents written to Neo4j")


def query():
    print("Graph RAG - Query Mode (type 'exit' to quit)\n")
    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        try:
            answer = ask(question)
            print(f"\nAnswer: {answer}\n")
        except Exception as e:
            print(f"[ERROR] {e}")
        print("-" * 50)


def run():
    if len(sys.argv) > 1 and sys.argv[1] == "--query":
        query()
    else:
        ingest()


if __name__ == "__main__":
    run()