"""Criteria shaped like the property server's `build_saved_search_input` output.

A saved search must carry what that server always produces: `SortBy`, `mode` and `status` in
`searchFilters`, a link under `explore/listings/`, and an Elasticsearch query with a `bool` object
(see the synced fixture `saved_search_input_for_sale.json` in the orchestrator repo). The save tool
refuses anything else (S22.3), so tests that need a VALID proposal build it with these helpers
instead of hand-writing `{"city": "Del Mar"}`.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote, urlencode

#: The three keys the property server always sets. `SortBy` is required on create (the API does not
#: default it); the API stores it back as `sortBy`.
BASE_FILTERS: dict[str, Any] = {"SortBy": "new", "mode": "forSale", "status": "active"}

#: Their query-string form (`url_matches_filters` needs every filter key to appear in the link).
_BASE_QUERY: dict[str, str] = {"status": "active", "mode": "forSale", "sortBy": "new"}

VALID_ES_QUERY = '{"bool": {}}'


def filters(**extra: Any) -> dict[str, Any]:
    """Valid `searchFilters` plus the given criteria, e.g. `filters(city="Del Mar")`."""
    return {**BASE_FILTERS, **extra}


def criteria_url(path: str = "explore/listings/for-sale", **params: str) -> str:
    """A valid `searchUrl`: `path` plus the given criteria and the three base keys."""
    query = {**params, **{k: v for k, v in _BASE_QUERY.items() if k not in params}}
    return f"{path}?{urlencode(query, quote_via=quote)}"
