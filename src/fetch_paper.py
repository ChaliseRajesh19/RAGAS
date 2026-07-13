import arxiv

client = arxiv.Client()

def fetch_paper(query: str, max_results: int=20):
    search = arxiv.Search(
        query=query,
        max_results=max_results
    )
    results = client.results(search)
    answer = []
    for result in results:
        answer.append(
            {
                "id": result.entry_id,
                "title": result.title,
                "abstract": result.summary
            }
        )
    return answer

    



