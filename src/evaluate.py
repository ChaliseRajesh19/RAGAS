from .rag_pipeline import rag_pipeline
from ragas import RunConfig, evaluate
from ragas.metrics import faithfulness,context_precision, context_recall,AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from .utils import llm, embeddings

llm_wrapper = LangchainLLMWrapper(llm)
embeddings_wrapper = LangchainEmbeddingsWrapper(embeddings)

answer_relevancy = AnswerRelevancy(strictness=1)


def eval_rag(qa_pairs: list, vectorstore):
    dataset= []
    for pair in qa_pairs:
        answer, contexts = rag_pipeline(vectorstore, pair['question'])
        dataset.append({
            "user_input": pair['question'],
            "response": answer,
            "retrieved_contexts": contexts,
            "reference": pair['answer'],
        })
    return dataset

def run_ragas_evaluation(dataset: list):
    hf_dataset = Dataset.from_list(dataset)
    results = evaluate(
        dataset=hf_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm_wrapper,
        embeddings=embeddings_wrapper,
        run_config=RunConfig(max_workers=1, timeout=120)
    )
    return results

