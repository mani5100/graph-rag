import sys
import time
from graph_rag.ingestion.loader import load_documents
from graph_rag.ingestion.splitter import split_documents
from graph_rag.ingestion.extractor import extract_triplets
from graph_rag.ingestion.graph_writer import GraphWriter
from graph_rag.query.schema_fetcher import invalidate_cache
from graph_rag.query_pipeline import ask


def ingest():
    docs = load_documents()
    if not docs:
        return

    chunks = split_documents(docs)
    writer = GraphWriter()
    total = 0
    failed = 0

    for i, chunk in enumerate(chunks):
        print(f"[PIPELINE] Chunk {i+1}/{len(chunks)}")
        retries = 3
        for attempt in range(retries):
            try:
                triplets = extract_triplets(chunk.page_content)
                for t in triplets:
                    try:
                        writer.write_triplet(t["subject"], t["relation"], t["object"])
                        total += 1
                    except KeyError:
                        continue
                break
            except Exception as e:
                if attempt < retries - 1:
                    print(f"[RETRY] Chunk {i+1} attempt {attempt+2}/{retries}")
                    time.sleep(3)
                else:
                    print(f"[FAILED] Chunk {i+1} after {retries} attempts: {e}")
                    failed += 1

    writer.close()

    # invalidate schema cache after new ingestion
    invalidate_cache()

    print(f"\n[DONE] {total} triplets written | {failed} chunks failed")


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