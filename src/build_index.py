from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def build_index(chunks : list):
    texts = [chunk['chunk_text'] for chunk in chunks]
    ids = [chunk['id'] for chunk in chunks]
    titles = [chunk['title'] for chunk in chunks]

    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=[{"id": id, "title": title} for id, title in zip(ids, titles)])
    return vectorstore

