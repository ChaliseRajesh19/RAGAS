# RAGAS

An end-to-end retrieval-augmented generation evaluation pipeline built with LangChain and RAGAS.

The project:

1. Fetches papers from arXiv for a user-provided search query.
2. Splits paper abstracts into chunks.
3. Builds a FAISS vector index from those chunks.
4. Uses a Groq-hosted chat model to generate question-answer pairs.
5. Runs the RAG pipeline for retrieval and answer generation.
6. Evaluates the results with RAGAS metrics such as faithfulness, answer relevancy, context precision, and context recall.

## Project Structure

```text
main.py
src/
	build_index.py
	chunking.py
	evaluate.py
	fetch_paper.py
	generate_qa.py
	rag_pipeline.py
	utils.py
eval_dataset/
results/
```

## Requirements

- Python 3.10+ recommended
- A Groq API key
- Internet access for arXiv downloads and model calls

The code depends on packages including:

- `arxiv`
- `datasets`
- `faiss-cpu`
- `langchain`
- `langchain-community`
- `langchain-groq`
- `langchain-huggingface`
- `langchain-text-splitters`
- `pydantic`
- `python-dotenv`
- `ragas`
- `sentence-transformers`

## Setup

Create and activate a virtual environment, then install the dependencies you need for the pipeline.

```bash
pip install arxiv datasets faiss-cpu langchain langchain-community langchain-groq langchain-huggingface langchain-text-splitters pydantic python-dotenv ragas sentence-transformers
```

Create a `.env` file in the project root with your Groq settings:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL_NAME=your_groq_model_name
```

If you run into the `langchain_community.chat_models.vertexai` import issue with `ragas 0.4.3`, use `langchain-community 0.3.31` in this workspace.

## Run

The default entry point is `main.py`.

```bash
python main.py
```

By default, `main.py` searches for papers with the query `attention mechanism transformer`. To use a different topic, edit the `query` value in `main.py` or wrap `main(query)` from your own script.

## How It Works

`main.py` orchestrates the full flow:

1. `fetch_paper(query, max_results)` downloads paper metadata and abstracts from arXiv.
2. `chunk_splitter(...)` breaks abstracts into overlapping text chunks.
3. `build_index(...)` embeds the chunks with `sentence-transformers/all-MiniLM-L6-v2` and stores them in FAISS.
4. `generate_qa(...)` prompts the Groq LLM to create question-answer pairs from each chunk.
5. `eval_rag(...)` retrieves contexts with the vector store and builds a RAGAS-ready dataset.
6. `run_ragas_evaluation(...)` evaluates the dataset with RAGAS.

## Notes

- The project currently uses paper abstracts, not full PDFs.
- `eval_dataset/` and `results/` are present as output folders, but they are empty in the current workspace.
- The evaluation schema uses `ground_truths` as a list when working with RAGAS datasets.
- Example RAGAS results from an evaluation run: faithfulness `1.0000`, answer relevancy `0.7345`, context precision `0.7500`, and context recall `0.8000`.

## Troubleshooting

- If embeddings fail to initialize, make sure `sentence-transformers` is installed and the environment can download the model.
- If Groq requests fail, confirm `GROQ_API_KEY` and `GROQ_MODEL_NAME` are set correctly.
- If RAGAS import errors appear, check the pinned `langchain-community` version noted above.
