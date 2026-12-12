import arxiv
from mcp.server.mcpserver import MCPServer
from pathlib import Path
from urllib.request import urlretrieve

mcp_server = MCPServer("research_arxiv", description="Research arXiv papers related to a topic")

@mcp_server.tool(name="search_arxiv", description="Search arXiv for papers related to a topic")
def search_arxiv(topic: str, max_results: int) -> list[str]:
    ''' Search arXiv for papers related to the given topic and return their ID and titles. '''
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    results = [f"{result.entry_id}: {result.title}" for result in arxiv.Client().results(search)]
    return results

@mcp_server.tool(name="download_paper", description="Download a paper from arXiv by its ID")
def download_paper(url: str, output_dir: str) -> str:
    ''' Download the paper with the given arXiv ID and save it to the specified directory. '''

    paper_id = (url.removeprefix("http://arxiv.org/abs/").removeprefix("https://arxiv.org/abs/"))
    search = arxiv.Search(id_list=[paper_id])
    paper = next(arxiv.Client().results(search), None)
    if paper is None:
        raise ValueError(f"Paper with URL {url} not found.")
    if not paper.pdf_url:
        raise ValueError(f"Paper with URL {url} does not have a PDF available.")

    destination = f"{output_dir}/{url.split('/')[-1]}.pdf"
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    urlretrieve(paper.pdf_url, destination)
    return destination

@mcp_server.prompt(
    name="research_arxiv_topic",
    title="Research an arXiv topic",
    description="Find relevant arXiv papers and optionally download selected papers.",
)
def research_arxiv_topic(topic: str, max_results: int = 5) -> str:
    """Create instructions for researching a topic with the arXiv tools."""
    return (
        f"Research the topic: {topic}\n"
        f"Use the search_arxiv tool with this topic and max_results={max_results}. "
        "Present the returned paper IDs and titles. The search results do not include "
        "abstracts or paper contents, so do not infer their findings. If I ask to "
        "download a paper, ask me to select its ID and provide a destination folder "
        "if I have not already done so, then use download_paper with its arXiv URL "
        "and the chosen folder. Report the returned file path."
    )

if __name__ == "__main__":
    local = False  # Set to True to run the server locally with stdio transport
    if local:
        mcp_server.run(transports=['stdio'])
    else:
        print("Starting MCP server on http://127.0.0.1:8001/mcp")
        mcp_server.run(transport="streamable-http", host="127.0.0.1", port=8001)

# Test local with: `npx -y @modelcontextprotocol/inspector  uv run .\src\mcp_server.py`