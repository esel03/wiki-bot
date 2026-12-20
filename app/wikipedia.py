import httpx

from app.config import Settings
from app.contracts import Component, ErrorCode, ModuleError, Page, SearchRequest, SearchResult
from app.provider_http import http_boundary


class Wikipedia:
    URL = "https://ru.wikipedia.org/w/api.php"

    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def _query(self, **params):
        response = await self.client.get(
            self.URL,
            params={"action": "query", "format": "json", "formatversion": 2, **params},
            headers={"User-Agent": self.settings.wiki_user_agent},
            timeout=self.settings.wiki_timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or "error" in payload:
            raise ModuleError(Component.KNOWLEDGE, ErrorCode.INVALID_RESPONSE)
        query = payload.get("query", {})
        if not isinstance(query, dict):
            raise ModuleError(Component.KNOWLEDGE, ErrorCode.INVALID_RESPONSE)
        return query

    async def search(self, request: SearchRequest) -> SearchResult:
        with http_boundary(Component.KNOWLEDGE):
            result = await self._query(list="search", srsearch=request.query, srnamespace=0, srlimit=3)
            ids = [row["pageid"] for row in result["search"]]
            if len(ids) > 3 or any(type(page_id) is not int or page_id <= 0 for page_id in ids):
                raise ModuleError(Component.KNOWLEDGE, ErrorCode.INVALID_RESPONSE)
            pages = []
            for page_id in ids:
                page = await self._article(page_id)
                if page is not None:
                    pages.append(page)
            return SearchResult(pages=tuple(pages))

    async def _article(self, page_id: int) -> Page | None:
        # TextExtracts returns only one full extract per request.
        result = await self._query(
            pageids=page_id, prop="extracts|info", explaintext=1, inprop="url",
        )
        for page in result["pages"]:
            if page.get("extract") and page.get("fullurl"):
                return Page(
                    id=page_id, title=page["title"], url=page["fullurl"],
                    excerpt=page["extract"][:12000],
                )
        return None
