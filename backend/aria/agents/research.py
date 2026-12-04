"""Research agent: looks things up on Wikipedia, then answers from what it found.

Wikipedia is the only source because its API needs no key and doesn't block
bots. It's weak for news, prices and scores, and the prompt tells the model
to say so rather than make something up. Plugging in a search API (Brave,
Tavily, SerpAPI) means writing another `search()`.
"""
from __future__ import annotations

import logging
import re

import httpx

from aria.agents.base import Agent, AgentContext, AgentReply

log = logging.getLogger(__name__)

WIKI_API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "ARIA-X/2.1 (personal assistant; github.com/Aranya2801)"}

_FILLER = re.compile(
    r"^(please |can you |could you )?(search( the web| online)?( for)?|google|look up|find( me)?( out)?|"
    r"research|tell me about|what('s| is| are)( the)?( latest)?( on| about)?)\s+", re.I)


def search_query(text: str) -> str:
    q = _FILLER.sub("", text.strip().rstrip("?"))
    return q or text


async def wiki_search(client: httpx.AsyncClient, query: str, n: int = 3) -> list[dict]:
    r = await client.get(WIKI_API, headers=UA, params={
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query,
        "gsrlimit": n, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
        "exsentences": 4, "inprop": "url",
    })
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages", {}).values()
    pages = sorted(pages, key=lambda p: p.get("index", 99))
    return [{"title": p["title"], "url": p["fullurl"], "extract": p.get("extract", "")}
            for p in pages if p.get("extract")]


class ResearchAgent(Agent):
    name = "research"
    written_output = True
    temperature = 0.3
    max_tokens = 900
    instructions = """Answer using the search results given below. Cite sources inline as [1], [2].
If the results don't answer the question (common for news, prices, sports scores or
anything from the last few weeks), say that clearly and suggest where to check.
Don't fill gaps from memory and present it as found."""

    async def handle(self, ctx: AgentContext) -> AgentReply:
        services = ctx.services
        results: list[dict] = []
        if services and services.settings.research_enabled:
            try:
                results = await wiki_search(services.http, search_query(ctx.text))
            except (httpx.HTTPError, ValueError) as e:
                log.warning("wikipedia search failed: %s", e)

        sources = [{"title": r["title"], "url": r["url"]} for r in results]
        if not ctx.has_llm:
            if not results:
                return AgentReply(text="I couldn't search right now, and without a language model "
                                       "I can't answer this from memory either.")
            top = results[0]
            return AgentReply(text=f"From Wikipedia, {top['title']}: {top['extract']}",
                              meta={"sources": sources})

        if results:
            block = "\n\n".join(f"[{i}] {r['title']} ({r['url']})\n{r['extract']}"
                                for i, r in enumerate(results, 1))
            extra = "Search results:\n" + block
        else:
            extra = "Search returned nothing (or failed). Say you couldn't look it up."
        return AgentReply(request=self.build_request(ctx, extra), meta={"sources": sources})
