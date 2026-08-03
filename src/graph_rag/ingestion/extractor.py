from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from graph_rag.core.config import settings


def get_transformer() -> LLMGraphTransformer:
    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model=settings.ollama_model,
        temperature=0,
    )

    return LLMGraphTransformer(llm=llm)


def extract_graph_documents(chunks: list) -> list:
    transformer = get_transformer()
    total = len(chunks)
    graph_docs = []

    print(f"[EXTRACTOR] Processing {total} chunks...")

    for i, chunk in enumerate(chunks, 1):
        try:
            result = transformer.convert_to_graph_documents([chunk])
            graph_docs.extend(result)
            nodes = len(result[0].nodes) if result else 0
            rels = len(result[0].relationships) if result else 0
            print(f"  [{i}/{total}] nodes={nodes} rels={rels}")
        except Exception as e:
            print(f"  [{i}/{total}] FAILED: {e}")
            continue

    print(f"[EXTRACTOR] Done. {len(graph_docs)} graph documents extracted.")
    return graph_docs