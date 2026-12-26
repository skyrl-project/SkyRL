from skyrl_agent.tools.base import BaseTool, register_tool, json_loads
from concurrent.futures import ThreadPoolExecutor
from typing import Union
import json
import logging
import os

import requests


@register_tool("keenable_search_engine")
class KeenableSearchEngine(BaseTool):
    """
    A tool that performs batched web searches using the Keenable search API.
    It is opt-in: `search_engine` (Serper) is unchanged and stays what the bundled configs use.
    Set the KEENABLE_API_KEY environment variable and list the tool, for example:
    tools: ["keenable_search_engine", "web_browser", "finish"]
    To run it standalone: KEENABLE_API_KEY="<your_api_key>" python -m skyrl_agent.tools.keenable_search_engine
    """

    api_url = "https://api.keenable.ai/v1/search"

    def __init__(self):
        super().__init__()
        self.keenable_api_key = os.getenv("KEENABLE_API_KEY")
        if not self.keenable_api_key:
            raise ValueError("KEENABLE_API_KEY environment variable is required")

    name = "keenable_search_engine"
    description = (
        "Performs batched web searches: supply an array 'query'; the tool retrieves the top 10 results for each query in one call.\n\n"
        'For search_engine, query must be JSON array: ["term1", "term2"] NOT [term1, term2] or [["term1", "term2"]]'
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Array of query strings. Include multiple complementary search queries in a single call.\n\n"
                    'For search_engine, query must be JSON array: ["term1", "term2"] NOT [term1, term2] or [["term1", "term2"]]'
                ),
            },
        },
        "required": ["query"],
    }

    # Same optional blocklists as `search_engine` and `youcom_search_engine`:
    #   SEARCH_BLOCKLIST_DOMAINS: comma-separated domains to exclude (e.g., "huggingface.co,github.com")
    #   SEARCH_BLOCKLIST_KEYWORDS: comma-separated keywords to filter out (e.g., "gpqa,web_research_hle")
    #   SEARCH_NEGATIVE_FILTERS: if "true" (default), blocklisted domains are also sent to the API as
    #   `exclude_domains`, so they are dropped server-side instead of via `-site:` terms in the query.
    _default_block_domains = os.getenv(
        "SEARCH_BLOCKLIST_DOMAINS",
        "huggingface.co,github.com,gitlab.com,chegg.com,coursehero.com,studocu.com,brainly.com,quizlet.com",
    ).strip()
    _default_block_keywords = os.getenv(
        "SEARCH_BLOCKLIST_KEYWORDS",
        "gpqa,Chemistry-GPQA,gpqa-diamond",
    ).strip()
    _use_negative_filters = os.getenv("SEARCH_NEGATIVE_FILTERS", "true").lower() == "true"

    blocklist_domains = {d.strip().lower() for d in _default_block_domains.split(",") if d.strip()}
    blocklist_keywords = {k.strip().lower() for k in _default_block_keywords.split(",") if k.strip()}

    # Keenable snippets are page text and can run to thousands of characters; keep them short like Serper's.
    snippet_max_length = int(os.getenv("KEENABLE_SNIPPET_MAX_LENGTH", "400"))

    def _process_results(self, results: list):
        filtered_pages = []
        for p in results:
            try:
                link = str(p.get("url", ""))
                title = str(p.get("title", ""))
                snippet = str(p.get("snippet", ""))
                link_l = link.lower()
                combined_l = f"{title} {snippet} {link}".lower()
                blocked_domain = any(d in link_l for d in self.blocklist_domains) if self.blocklist_domains else False
                blocked_keyword = (
                    any(k in combined_l for k in self.blocklist_keywords) if self.blocklist_keywords else False
                )
                if not blocked_domain and not blocked_keyword:
                    filtered_pages.append(p)
            except Exception as e:
                logging.warning(f"Error processing a search result: {e}", exc_info=True)
                filtered_pages.append(p)
        return filtered_pages

    def keenable_search(self, query: str):
        """
        Performs a search using the Keenable API.

        Args:
            query (str): The search query string

        Returns:
            str: Formatted search results or error message
        """
        headers = {
            "X-API-Key": self.keenable_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "max_results": 10,
            "snippet_max_length": self.snippet_max_length,
        }
        if self._use_negative_filters and self.blocklist_domains:
            payload["exclude_domains"] = sorted(self.blocklist_domains)

        for i in range(5):
            try:
                response = requests.post(self.api_url, headers=headers, data=json.dumps(payload), timeout=30)
                results = response.json()
                break
            except (requests.exceptions.RequestException, ValueError) as e:
                if i == 4:
                    return f"Keenable search encountered error {e} for query '{query}'."
                continue

        if response.status_code != 200:
            return f"Search API error: {response.status_code} - {response.text}"

        try:
            if "results" not in results:
                return f"No results found for query: '{query}'. Use a less specific query."

            filtered_pages = self._process_results(results.get("results", []))

            web_snippets = []
            for idx, page in enumerate(filtered_pages, start=1):
                snippet = ""
                if page.get("snippet"):
                    snippet = "\n" + page["snippet"]
                web_snippets.append(f"{idx}. [{page.get('title', '')}]({page.get('url', '')})\n{snippet}")

            return (
                f"A Keenable search for '{query}' found {len(web_snippets)} results:\n\n## Web Results\n"
                + "\n\n".join(web_snippets)
            )
        except Exception as e:
            return f"Error parsing search results for '{query}': {str(e)}"

    def call(self, params: dict, **kwargs) -> Union[str, dict]:
        """
        Executes web search queries.

        Args:
            params (dict): Dictionary containing 'query' (array of strings or single string).
            **kwargs: Additional keyword arguments.

        Returns:
            str or dict: The search results or an error message.
        """
        # Same parameter handling as `search_engine`.
        raw: dict
        if isinstance(params, dict):
            raw = dict(params)
        else:
            try:
                raw = json_loads(params) if isinstance(params, str) else {"query": params}
            except Exception:
                raw = {"query": params}

        def _normalize_query(q):
            if q is None:
                return None
            if isinstance(q, str):
                s = q.strip()
                if s.startswith("[") and s.endswith("]"):
                    try:
                        q = json.loads(s)
                    except Exception:
                        return [q]
                else:
                    return [q]
            if isinstance(q, list):
                flat = []
                for item in q:
                    if isinstance(item, list):
                        flat.extend([str(x) for x in item])
                    else:
                        flat.append(str(item))
                return flat
            return [str(q)]

        normalized_query = _normalize_query(raw.get("query"))
        if not normalized_query:
            return {
                "error": "Query parameter is required.",
                "hint": "Provide a JSON array of search strings.",
                "example": {"query": ["term1", "term2"]},
            }

        raw["query"] = normalized_query

        try:
            params = self._verify_json_format_args(raw)
        except Exception as e:
            return {
                "error": f"Invalid parameters: {str(e)}",
                "hint": "query must be an array of strings (no nested arrays).",
                "example": {"query": ["term1", "term2"]},
            }

        query = params.get("query")

        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                response = list(executor.map(self.keenable_search, query))
            return {"results": "\n=======\n".join(response)}
        except Exception as e:
            return {"error": f"Search failed: {str(e)}"}


if __name__ == "__main__":
    tool = KeenableSearchEngine()
    result = tool.call({"query": ["python programming", "machine learning"]})
    print("Test Result:", result)
