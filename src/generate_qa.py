import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from .utils import llm

load_dotenv()

class QAConfig(BaseModel):

    question : str = Field(..., description="The question to be answered based on the paper's content. not invented or from outside information")
    answer : str = Field(..., description="The answer to the question based on the paper's content not from outside information")


llm_with_structured_output = llm.with_structured_output(QAConfig)

def build_prompt(chunk : str):
    prompt = f"""
    your are research assistant, you will be given a chunk of text from a research paper, and your task is to answer the question based on the content of the paper. You should not invent information or use outside knowledge. If the answer is not present in the text, please respond with "The answer is not present in the text.
    Here is the chunk of text from the research paper:
    {chunk}
    Please answer the following question based on the content of the paper
    """
    return prompt


def generate_qa(chunks : list):
    qa_pairs = [] 
    for chunk in chunks:
        prompt = build_prompt(chunk['chunk_text'])
        response = llm_with_structured_output.invoke(prompt)
        qa_pairs.append({
            "id": chunk['id'],
            "title": chunk['title'],
            "question": response.question,
            "answer": response.answer
        })

    return qa_pairs
