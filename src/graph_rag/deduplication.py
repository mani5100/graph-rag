import json
import numpy as np
from datetime import datetime
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from graph_rag.core.config import settings

AUTO_MERGE_THRESHOLD = 0.95      # auto merge, safe zone
REVIEW_MERGE_THRESHOLD = 0.88   # auto merge, logged for audit


def get_all_nodes(driver) -> list[dict]:
    with driver.session() as session:
        result = session.run("""
            MATCH (n:__Entity__)
            WHERE n.id IS NOT NULL
            RETURN elementId(n) AS eid, n.id AS id
        """)
        return [{"eid": r["eid"], "id": r["id"]} for r in result]


def embed_nodes(node_ids: list[str]) -> np.ndarray:
    embedder = OpenAIEmbeddings(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model="nomic-embed-text",
        check_embedding_ctx_length=False,
        tiktoken_enabled=False,
    )
    print(f"[DEDUP] Embedding {len(node_ids)} nodes...")  # ← node_ids not nodes
    vectors = embedder.embed_documents(node_ids)
    return np.array(vectors)


def find_similar_pairs(nodes: list[dict], vectors: np.ndarray) -> dict:
    print(f"[DEDUP] Computing similarity matrix ({len(nodes)}x{len(nodes)})...")
    matrix = cosine_similarity(vectors)

    auto_pairs = []    # >= 0.95
    audit_pairs = []   # 0.88 - 0.95

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            score = float(matrix[i][j])
            if score >= AUTO_MERGE_THRESHOLD:
                auto_pairs.append((
                    nodes[i]["eid"], nodes[j]["eid"],
                    nodes[i]["id"], nodes[j]["id"],
                    round(score, 4)
                ))
            elif score >= REVIEW_MERGE_THRESHOLD:
                audit_pairs.append((
                    nodes[i]["eid"], nodes[j]["eid"],
                    nodes[i]["id"], nodes[j]["id"],
                    round(score, 4)
                ))

    auto_pairs.sort(key=lambda x: x[4], reverse=True)
    audit_pairs.sort(key=lambda x: x[4], reverse=True)

    print(f"[DEDUP] Auto merge pairs (>={AUTO_MERGE_THRESHOLD}): {len(auto_pairs)}")
    print(f"[DEDUP] Audit merge pairs ({REVIEW_MERGE_THRESHOLD}-{AUTO_MERGE_THRESHOLD}): {len(audit_pairs)}")

    return {"auto": auto_pairs, "audit": audit_pairs}


def get_canonical_id(id1: str, id2: str) -> str:
    # keep the longer, more descriptive id
    return max(id1, id2, key=len)


def merge_pairs(driver, pairs: list[tuple], label: str) -> list[dict]:
    log = []
    merged = 0
    skipped = 0

    with driver.session() as session:
        for eid1, eid2, id1, id2, score in pairs:
            canonical = get_canonical_id(id1, id2)
            try:
                session.run("""
                    MATCH (a) WHERE elementId(a) = $eid1
                    MATCH (b) WHERE elementId(b) = $eid2
                    WITH [a, b] AS nodes
                    CALL apoc.refactor.mergeNodes(nodes, {
                        properties: "discard",
                        mergeRels: true
                    })
                    YIELD node
                    SET node.id = $canonical
                    RETURN node
                """, eid1=eid1, eid2=eid2, canonical=canonical)

                log.append({
                    "zone": label,
                    "score": score,
                    "id1": id1,
                    "id2": id2,
                    "canonical": canonical,
                    "status": "merged"
                })
                merged += 1

            except Exception as e:
                log.append({
                    "zone": label,
                    "score": score,
                    "id1": id1,
                    "id2": id2,
                    "canonical": canonical,
                    "status": f"failed: {e}"
                })
                skipped += 1

    print(f"[DEDUP] [{label}] merged={merged} skipped={skipped}")
    return log


def save_log(log: list[dict]):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"dedup_log_{timestamp}.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"[DEDUP] Log saved to {path}")


def deduplicate():
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )

    try:
        # 1. fetch all nodes
        nodes = get_all_nodes(driver)
        print(f"[DEDUP] Loaded {len(nodes)} nodes from Neo4j")

        if not nodes:
            print("[DEDUP] No nodes found.")
            return

        # 2. embed
        node_ids = [n["id"] for n in nodes]
        vectors = embed_nodes(node_ids)

        # 3. find pairs
        pairs = find_similar_pairs(nodes, vectors)

        # 4. merge auto pairs
        full_log = []
        if pairs["auto"]:
            print(f"\n[DEDUP] Merging {len(pairs['auto'])} auto pairs...")
            full_log.extend(merge_pairs(driver, pairs["auto"], "auto"))

        # 5. merge audit pairs
        if pairs["audit"]:
            print(f"\n[DEDUP] Merging {len(pairs['audit'])} audit pairs...")
            full_log.extend(merge_pairs(driver, pairs["audit"], "audit"))

        # 6. save log
        if full_log:
            save_log(full_log)
        else:
            print("[DEDUP] Nothing to merge.")

    finally:
        driver.close()
        print("[DEDUP] Done.")


if __name__ == "__main__":
    deduplicate()