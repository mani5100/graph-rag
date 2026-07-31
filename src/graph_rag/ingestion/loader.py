import os
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from graph_rag.core.config import settings
from graph_rag.core.exceptions import DocumentLoadError


def load_documents(pdf_dir: str = settings.pdf_dir):
    all_docs = []

    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"[LOADER] No PDFs found in '{pdf_dir}'")
        return []

    for filename in pdf_files:
        path = os.path.join(pdf_dir, filename)
        try:
            loader = PyMuPDF4LLMLoader(path,mode="page")
            docs = loader.load()
            print(f"[LOADER] '{filename}' → {len(docs)} pages")
            all_docs.extend(docs)
        except Exception as e:
            raise DocumentLoadError(f"Failed to load '{filename}': {e}")

    print(f"[LOADER] Total pages loaded: {len(all_docs)}")
    return all_docs