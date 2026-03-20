# Auxiliary functions for RAG system

import os
import faiss
import numpy as np
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = "nomic-embed-text"

# EMBEDDING
def get_embedding(text):

    response = ollama.embed(model=EMBED_MODEL, input=text)
    return response["embeddings"][0]

# DOCUMENT HANDLER
def load_documents(folder_path):

    docs = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        content = None

        # .txt handler
        if filename.endswith(".txt") or filename.endswith(".md"):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

        # .pdf handler
        elif filename.endswith(".pdf"):
            from PyPDF2 import PdfReader
            reader = PdfReader(filepath)
            content = "\n".join(page.extract_text() or "" for page in reader.pages)

        # .docx handler
        elif filename.endswith(".docx"):
            from docx import Document
            doc = Document(filepath)
            content = "\n".join(p.text for p in doc.paragraphs)

        # .csv handler
        elif filename.endswith(".csv"):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

        if content and content.strip():
            docs.append({"content": content, "source": filename})

    return docs

# TEXT SPLITTER
def split_text(text, chunk_size=500, chunk_overlap=50):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)

# INDEX BUILDER
def build_index(folder_path):
    
    docs = load_documents(folder_path)
    chunks = []
    for doc in docs:
        parts = split_text(doc["content"])
        for part in parts:
            chunks.append({"content": part, "source": doc["source"]})

    # embed all chunks
    embeddings = [get_embedding(chunk["content"]) for chunk in chunks]
    embeddings_np = np.array(embeddings, dtype="float32")

    # build FAISS index
    dimension = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)

    return index, chunks

# SIMILARITY SEARCH AND RETRIEVAL
def retrieve(query, index, chunks, top_k=3):
    
    query_embedding = np.array([get_embedding(query)], dtype="float32")
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]