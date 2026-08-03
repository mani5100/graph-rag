import json
import os
from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter


def save_chunks_log(chunks: list, log_dir: str = "./logs"):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, f"chunks_{timestamp}.json")

    data = [
        {
            "index": i,
            "source": chunk.metadata.get("source", "unknown"),
            "page": chunk.metadata.get("page", "unknown"),
            "char_count": len(chunk.page_content),
            "content": chunk.page_content
        }
        for i, chunk in enumerate(chunks)
    ]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"[SPLITTER] Chunk log saved to {path}")


def split_documents(docs, chunk_size: int = 800, chunk_overlap: int = 100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"[SPLITTER] {len(chunks)} chunks created")

    save_chunks_log(chunks)

    return chunks