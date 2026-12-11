"""S22.3 (VA-587): the saved-search server refuses criteria that are not property-server shaped.

Background (VA-584): when a save request states its own criteria ("3 bedroom homes for sale in
Pasadena under 900000") and only `saved_search` is selected, the model builds the filters, the
Elasticsearch query and the link by hand. `url_matches_filters` only checks that the link agrees
with the filters, and a hand-built pair agrees with itself, so the server used to say `ready` and
only the final GuestSite call refused it (`SearchFilters.SortBy ... is required`). A default
`SortBy` would be worse: the save would succeed with invented criteria. These tests pin the check
that refuses them, on the create path and on the update path.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

from mcp.server.fastmcp import FastMCP
import pytest

from _criteria import VALID_ES_QUERY, criteria_url, filters
from vesta_saved_search.client import SavedSearchClient
from vesta_saved_search.models import SavedSearchRecord
from vesta_saved_search.naming import criteria_shape_message, criteria_shape_problems
from vesta_saved_search.proposals import ProposalStore
from vesta_saved_search.tools import (
    PROPOSE_SAVED_SEARCH_KEY,
    UPDATE_SAVED_SEARCH_KEY,
    ProposeSavedSearchParams,
    UpdateSavedSearchParams,
    register_tools,
)

pytestmark = pytest.mark.unit

TOKEN = "tok-a"

#: The orchestrator repo's synced fixture `tests/fixtures/shared/saved_search_input_for_sale.json`
#: (the output of the property server's `build_saved_search_input`), copied here as the shape a
#: VALID proposal has. If the property server changes that shape, this copy must follow.
REAL_FOR_SALE: dict[str, Any] = {
    "criteriaSummary": "2+ bed, Echo Park, for sale",
    "esQuery": json.dumps(
        {
            "bool": {
                "must": [
                    {"range": {"bed": {"gte": 2}}},
                    {"terms": {"status": [5, 55]}},
                    {"term": {"city": {"value": "echo park"}}},
                ]
            }
        }
    ),
    "searchFilters": {
        "SortBy": "new",
        "bedMin": 2,
        "city": "Echo Park",
        "mode": "forSale",
        "status": "active,comingSoon",
    },
    "searchMode": "forSale",
    "searchUrl": (
        "explore/listings/for-sale?city=Echo%20Park&status=active,comingSoon"
        "&mode=forSale&bedMin=2&sortBy=new"
    ),
    "unsupportedFilters": [],
}

#: Run C of VA-584, as the model built it by hand: no `mode`, `status` or `SortBy`, invented filter
#: names (`bedsMin`, `state`), an invented query and a link that is not under explore/listings/.
RUN_C = {
    "searchFilters": {"bedsMin": 3, "city": "Pasadena", "priceMax": 900000, "state": "CA"},
    "esQuery": json.dumps({"query": {"match": {"beds": 3, "price": {"lte": 900000}}}}),
    "searchUrl": "/explore?mode=forSale&bedsMin=3&city=Pasadena&priceMax=900000&state=CA",
}


# --------------------------------------------------------------------------- #
# criteria_shape_problems: the pure check
# --------------------------------------------------------------------------- #


def _problems(**overrides: Any) -> list[str]:
    args: dict[str, Any] = {
        "search_filters": REAL_FOR_SALE["searchFilters"],
        "search_url": REAL_FOR_SALE["searchUrl"],
        "es_query": REAL_FOR_SALE["esQuery"],
    }
    args.update(overrides)
    return criteria_shape_problems(**args)


def test_the_real_for_sale_payload_has_no_problems() -> None:
    assert _problems() == []


@pytest.mark.parametrize(
    "mode, path",
    [("forRent", "explore/listings/for-rent"), ("Sold", "explore/listings/sold")],
)
def test_rent_and_sold_shaped_criteria_have_no_problems(mode: str, path: str) -> None:
    assert (
        _problems(
            search_filters=filters(mode=mode, city="Pasadena"),
            search_url=criteria_url(path, mode=mode, city="Pasadena"),
            es_query=VALID_ES_QUERY,
        )
        == []
    )


def test_run_c_is_refused_for_every_reason_at_once() -> None:
    problems = _problems(
        search_filters=RUN_C["searchFilters"], search_url=RUN_C["searchUrl"], es_query=RUN_C["esQuery"]
    )
    assert problems == [
        "searchFilters.SortBy is missing",
        "searchFilters.mode is missing",
        "searchFilters.status is missing",
        "searchUrl must start with explore/listings/",
        "esQuery must be a JSON object with a bool query",
    ]


@pytest.mark.parametrize("key", ["SortBy", "sortBy", "sortby", "SORTBY"])
def test_sortby_is_accepted_in_any_casing(key: str) -> None:
    """The API stores `SortBy` back as `sortBy`, so a record read from it must still pass."""
    stored_style = {k: v for k, v in REAL_FOR_SALE["searchFilters"].items() if k != "SortBy"} | {
        key: "new"
    }
    assert _problems(search_filters=stored_style) == []


@pytest.mark.parametrize("missing", ["SortBy", "mode", "status"])
def test_each_required_filter_key_is_required(missing: str) -> None:
    without = {k: v for k, v in REAL_FOR_SALE["searchFilters"].items() if k != missing}
    assert _problems(search_filters=without) == [f"searchFilters.{missing} is missing"]


@pytest.mark.parametrize("empty", ["", None, [], {}])
def test_an_empty_value_counts_as_missing(empty: Any) -> None:
    blank = {**REAL_FOR_SALE["searchFilters"], "SortBy": empty}
    assert _problems(search_filters=blank) == ["searchFilters.SortBy is missing"]


@pytest.mark.parametrize(
    "url",
    [
        "/explore/listings/for-sale?city=Echo%20Park",  # leading slash
        "explore?city=Echo%20Park",
        "listings/for-sale?city=Echo%20Park",
        "",
    ],
)
def test_the_link_must_start_with_explore_listings(url: str) -> None:
    assert _problems(search_url=url) == ["searchUrl must start with explore/listings/"]


@pytest.mark.parametrize(
    "es_query",
    [
        "not json at all",
        "",
        "[]",  # valid JSON, not an object
        '{"query": {}}',  # an object, but no bool
        '{"bool": []}',  # bool is not an object
        '{"bool": "x"}',
        "null",
    ],
)
def test_the_query_must_be_a_json_object_with_a_bool_object(es_query: str) -> None:
    assert _problems(es_query=es_query) == ["esQuery must be a JSON object with a bool query"]


def test_the_message_tells_the_model_what_to_do() -> None:
    message = criteria_shape_message(
        ["searchFilters.SortBy is missing", "searchUrl must start with explore/listings/"]
    )
    assert "searchFilters.SortBy is missing; searchUrl must start with explore/listings/" in message
    assert "build_saved_search_input" in message
    assert "run property_search first" in message


# --------------------------------------------------------------------------- #
# create path: propose_saved_search
# --------------------------------------------------------------------------- #


class _FakeMeta:
    def __init__(self, extra: dict[str, Any] | None) -> None:
        self.model_extra = extra


class _FakeRequestContext:
    def __init__(self, meta: object) -> None:
        self.meta = meta


class _FakeCtx:
    def __init__(self, token: str | None) -> None:
        extra = {"guestsite_bearer_token": token} if token else None
        self.request_context = _FakeRequestContext(_FakeMeta(extra))


def _app(client: SavedSearchClient) -> FastMCP:
    app = FastMCP("test")
    register_tools(app, client, proposal_store=ProposalStore())
    return app


def _client(existing: list[SavedSearchRecord] | None = None) -> AsyncMock:
    client = AsyncMock(spec=SavedSearchClient)
    client.list_saved_searches.return_value = existing or []
    return client


def _propose_params(**overrides: Any) -> ProposeSavedSearchParams:
    defaults: dict[str, Any] = {
        "name": "Echo Park Homes",
        "nameWasGenerated": True,
        "searchFilters": REAL_FOR_SALE["searchFilters"],
        "esQuery": REAL_FOR_SALE["esQuery"],
        "searchUrl": REAL_FOR_SALE["searchUrl"],
        "searchMode": "forSale",
        "criteriaSummary": REAL_FOR_SALE["criteriaSummary"],
        "unsupportedFilters": [],
        "notificationFrequency": "never",
    }
    defaults.update(overrides)
    return ProposeSavedSearchParams(**defaults)


async def _propose(app: FastMCP, params: ProposeSavedSearchParams) -> dict[str, Any]:
    tool = app._tool_manager.get_tool("propose_saved_search")
    assert tool is not None
    result: dict[str, Any] = await tool.fn(params, _FakeCtx(TOKEN))
    return result


async def test_run_c_payload_is_refused_before_any_http_call() -> None:
    """AC-22.3.1: the hand-built Pasadena proposal returns `invalid`, nothing is listed or written."""
    client = _client()

    result = await _propose(_app(client), _propose_params(name="Pasadena 3 bed", **RUN_C))

    envelope = result[PROPOSE_SAVED_SEARCH_KEY]
    assert envelope["status"] == "invalid"
    assert "searchFilters.SortBy is missing" in envelope["message"]
    assert "build_saved_search_input" in envelope["message"]
    assert "proposalId" not in envelope
    client.list_saved_searches.assert_not_called()
    client.create.assert_not_called()


async def test_the_real_for_sale_payload_is_ready() -> None:
    """AC-22.3.1, other half: what the property server produces still goes through."""
    client = _client()

    result = await _propose(_app(client), _propose_params())

    assert result[PROPOSE_SAVED_SEARCH_KEY]["status"] == "ready"
    client.create.assert_not_called()


async def test_a_stored_style_sortby_casing_is_accepted_on_create() -> None:
    """AC-22.3.2 through the tool: `sortBy` (as the API stores it) is as good as `SortBy`."""
    stored_style = {k: v for k, v in REAL_FOR_SALE["searchFilters"].items() if k != "SortBy"} | {
        "sortBy": "new"
    }

    result = await _propose(_app(_client()), _propose_params(searchFilters=stored_style))

    assert result[PROPOSE_SAVED_SEARCH_KEY]["status"] == "ready"


async def test_a_default_sortby_is_not_invented() -> None:
    """D-22.2: no default. Filters without `SortBy` are refused, not completed."""
    without = {k: v for k, v in REAL_FOR_SALE["searchFilters"].items() if k != "SortBy"}
    client = _client()

    result = await _propose(_app(client), _propose_params(searchFilters=without))

    assert result[PROPOSE_SAVED_SEARCH_KEY]["status"] == "invalid"
    assert "searchFilters.SortBy is missing" in result[PROPOSE_SAVED_SEARCH_KEY]["message"]
    client.list_saved_searches.assert_not_called()


# --------------------------------------------------------------------------- #
# update path: update_saved_search
# --------------------------------------------------------------------------- #


def _record(**overrides: Any) -> SavedSearchRecord:
    defaults: dict[str, Any] = {
        "saved_search_id": 42,
        "name": "Echo Park Homes",
        "search_mode": "forSale",
        "search_filters": REAL_FOR_SALE["searchFilters"],
        "search_url": "explore/listings/saved-search/42/for-sale?city=Echo%20Park",
        "notification_frequency": "daily",
        "new_listings_count": 0,
        "created_at": None,
        "last_update": None,
    }
    defaults.update(overrides)
    return SavedSearchRecord(**defaults)


def _update_params(**overrides: Any) -> UpdateSavedSearchParams:
    defaults: dict[str, Any] = {"savedSearchId": 42}
    defaults.update(overrides)
    return UpdateSavedSearchParams(**defaults)


async def _update(app: FastMCP, params: UpdateSavedSearchParams) -> dict[str, Any]:
    tool = app._tool_manager.get_tool("update_saved_search")
    assert tool is not None
    result: dict[str, Any] = await tool.fn(params, _FakeCtx(TOKEN))
    return result


async def test_a_hand_built_criteria_change_is_refused() -> None:
    """AC-22.3.3: changing criteria applies the same check as creating."""
    client = _client([_record()])

    result = await _update(
        _app(client),
        _update_params(
            searchMode="forSale", **{**RUN_C, "criteriaSummary": "Pasadena, 3 bed, for sale"}
        ),
    )

    envelope = result[UPDATE_SAVED_SEARCH_KEY]
    assert envelope["status"] == "invalid"
    assert "searchFilters.SortBy is missing" in envelope["message"]
    assert "proposalId" not in envelope
    client.update.assert_not_called()


async def test_a_real_criteria_change_is_ready() -> None:
    new = filters(city="Pasadena", bedMin=3)
    result = await _update(
        _app(_client([_record()])),
        _update_params(
            searchFilters=new,
            esQuery=VALID_ES_QUERY,
            searchUrl=criteria_url("explore/listings/for-sale", city="Pasadena", bedMin="3"),
            searchMode="forSale",
            criteriaSummary="Pasadena, 3+ bed, for sale",
        ),
    )

    assert result[UPDATE_SAVED_SEARCH_KEY]["status"] == "ready"


async def test_a_rename_is_not_affected_even_if_the_stored_criteria_predate_the_check() -> None:
    """AC-22.3.3: a record saved before this check can lack `mode`/`status`; renaming it must work."""
    legacy_filters = {"city": "Echo Park"}
    stored = _record(search_filters=legacy_filters)

    omitted = await _update(
        _app(_client([stored])),
        _update_params(
            name="Echo Park Favourites",
            nameWasGenerated=False,
            criteriaSummary="Echo Park, for sale",
        ),
    )
    resent = await _update(
        _app(_client([stored])),
        _update_params(
            name="Echo Park Favourites",
            nameWasGenerated=False,
            criteriaSummary="Echo Park, for sale",
            searchFilters=legacy_filters,
            esQuery=VALID_ES_QUERY,
            searchUrl="explore/listings/saved-search/42/for-sale?city=Echo%20Park",
            searchMode="forSale",
        ),
    )

    assert omitted[UPDATE_SAVED_SEARCH_KEY]["status"] == "ready"
    assert resent[UPDATE_SAVED_SEARCH_KEY]["status"] == "ready"


async def test_a_frequency_change_is_not_affected() -> None:
    stored = _record(search_filters={"city": "Echo Park"})

    result = await _update(_app(_client([stored])), _update_params(notificationFrequency="never"))

    assert result[UPDATE_SAVED_SEARCH_KEY]["status"] == "ready"
