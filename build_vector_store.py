import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = "data"
PERSIST_DIR = "vector_db"

def load_docs():
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    docs = loader.load()
    print(f"[build] loaded {len(docs)} docs")
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)
    print(f"[build] split into {len(chunks)} chunks")
    return chunks

def build_store(chunks):
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=PERSIST_DIR,
    )
    vectordb.persist()
    print("[build] vector store built and saved")

if __name__ == "__main__":
    os.makedirs(PERSIST_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    docs = load_docs()
    chunks = split_docs(docs)
    build_store(chunks)
