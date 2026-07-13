from langchain_text_splitters import RecursiveCharacterTextSplitter
from .fetch_paper import fetch_paper

def chunk_splitter(papers: list, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    all_chunks = []

    for paper in papers:
        text_pieces = splitter.split_text(paper['abstract'])

        for piece in text_pieces:
            all_chunks.append({
                "id":paper['id'],
                "title":paper['title'],
                "chunk_text":piece
            })
    return all_chunks 


