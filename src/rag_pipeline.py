import os
from .build_index import build_index
from dotenv import load_dotenv
from .utils import llm
load_dotenv()



def rag_pipeline(vectorstore, question: str, top_k: int = 3):
    results = vectorstore.similarity_search(question, k=top_k)
    text = " ".join([result.page_content for result in results])
    prompt = f"""
    You are a research assistant. You will be given a chunk of text from a research paper and a question. Your task is to answer the question based on the content of the paper. You should not invent information or use outside knowledge. If the answer is not present in the text, please respond with "The answer is not present in the text."
    
    Here is the chunk of text from the research paper:
    {text}
    
    Please answer the following question based on the content of the paper:
    {question}
    """
    response = llm.invoke(prompt)
    return response.content,[result.page_content for result in results]
