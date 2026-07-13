from src.build_index import build_index
from src.chunking import chunk_splitter
from src.fetch_paper import fetch_paper
from src.generate_qa import generate_qa
from src.evaluate import eval_rag, run_ragas_evaluation

def main(query: str):
    #fetch the papers from the arxiv
    papers = fetch_paper(query, 5)

    #split the papers into chunks 
    chunks = chunk_splitter(papers, 1000, 200)

    #build the vectorstore index
    vectorstore = build_index(chunks)

    #generate the question and answer pairs
    qa_pairs = generate_qa(chunks)

    #evaluate the question and answer pairs
    dataset = eval_rag(qa_pairs, vectorstore)

    results = run_ragas_evaluation(dataset)
    print(results)

if __name__ == "__main__":
    query = "attention mechanism transformer"
    main(query)

