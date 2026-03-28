"""
ingestion/loader.py
Document loaders for PDF, DOCX, URL, and plain text.
Feeds into the chunker and then the Azure AI Search index.
"""

from __future__ import annotations
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    WebBaseLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_core.documents import Document


def load_documents(source: str | list[str]) -> list[Document]:
    """
    Load documents from a file, directory, URL, or list of sources.

    Supported:
      - PDF files (.pdf)
      - Word documents (.docx)
      - Web URLs (http/https)
      - Plain text files (.txt, .md)
      - Directories (loads all supported files recursively)
    """
    if isinstance(source, list):
        docs = []
        for s in source:
            docs.extend(load_documents(s))
        return docs

    if source.startswith("http://") or source.startswith("https://"):
        return WebBaseLoader(source).load()

    path = Path(source)
    if path.is_dir():
        loaders = [
            DirectoryLoader(source, glob="**/*.pdf", loader_cls=PyPDFLoader),
            DirectoryLoader(source, glob="**/*.docx", loader_cls=Docx2txtLoader),
            DirectoryLoader(source, glob="**/*.txt", loader_cls=TextLoader),
            DirectoryLoader(source, glob="**/*.md", loader_cls=TextLoader),
        ]
        docs = []
        for loader in loaders:
            try:
                docs.extend(loader.load())
            except Exception:
                pass
        return docs

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(source).load()
    elif suffix == ".docx":
        return Docx2txtLoader(source).load()
    elif suffix in (".txt", ".md"):
        return TextLoader(source).load()
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


"""
ingestion/chunker.py
Chunking strategies — semantic, hierarchical, and sliding window.
"""

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)
from langchain_core.documents import Document


def semantic_chunk(
    docs: list[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Document]:
    """
    Semantic chunking — splits on sentence and paragraph boundaries.
    Best for narrative text (articles, reports, documentation).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def hierarchical_chunk(
    docs: list[Document],
    parent_chunk_size: int = 2048,
    child_chunk_size: int = 256,
) -> tuple[list[Document], list[Document]]:
    """
    Hierarchical chunking — creates parent (large) and child (small) chunks.
    Retrieve on child chunks (more precise), return parent chunk (more context).
    Used in parent-document retrieval pattern.
    """
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size, chunk_overlap=128
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size, chunk_overlap=32
    )

    parents = parent_splitter.split_documents(docs)
    children = []
    for i, parent in enumerate(parents):
        child_docs = child_splitter.create_documents(
            texts=[parent.page_content],
            metadatas=[{**parent.metadata, "parent_id": i}],
        )
        children.extend(child_docs)

    return parents, children


"""
ingestion/embedder.py
Embedding and indexing into Azure AI Search.
"""

import os
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_core.documents import Document


def get_embeddings() -> AzureOpenAIEmbeddings:
    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment="text-embedding-3-large",
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2024-08-01-preview",
        dimensions=3072,
    )


def index_documents(
    docs: list[Document],
    index_name: str | None = None,
) -> AzureSearch:
    """
    Embed and index documents into Azure AI Search.
    Creates the index if it doesn't exist.
    """
    embeddings = get_embeddings()
    index = index_name or os.getenv("AZURE_SEARCH_INDEX", "documents")

    vector_store = AzureSearch(
        azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        azure_search_key=os.getenv("AZURE_SEARCH_KEY"),
        index_name=index,
        embedding_function=embeddings.embed_query,
        fields=[
            {"name": "id", "type": "Edm.String", "key": True},
            {"name": "content", "type": "Edm.String", "searchable": True},
            {"name": "source", "type": "Edm.String", "filterable": True},
        ],
    )

    vector_store.add_documents(docs)
    print(f"Indexed {len(docs)} chunks into '{index}'")
    return vector_store
