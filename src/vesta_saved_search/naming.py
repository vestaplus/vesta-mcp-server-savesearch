"""Name/criteria collision matching and the URL/filters consistency check
(step N5 / VA-401).

Kept separate from `tools.py` because `propose_saved_search` and `save_search`
both need EXACTLY these rules — `save_search` re-runs them against live data
at write time per the plan ("both duplicate checks re-run against live data")
— and a second, slightly different reimplementation at the write site is
exactly the kind of drift that would make one of the two checks decorative.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from vesta_saved_search.fingerprint import criteria_fingerprint
from vesta_saved_search.models import SavedSearchRecord

#: Collapses runs of whitespace to one space before comparison, so
#: `"Del  Mar Homes "` and `"Del Mar Homes"` are recognised as the same name.
_WHITESPACE_RUN = re.compile(r"\s+")

#: Short, common words ignored when checking whether a generated name
#: "mentions" an unsupported filter. Without this, an unsupported filter
#: phrase like "with a pool" would flag almost any name containing "with" —
#: a word that carries no information about what the filter actually was.
_STOPWORDS = frozenset({"a", "an", "and", "for", "in", "of", "on", "the", "with"})

#: A word must be at least this long to count as "mentioning" an unsupported
#: filter. Guards the same false-positive direction as the stopword list: a
#: 2-3 letter overlap ("bed" inside "bedroom") is far more likely to be
#: coincidence than a name actually referencing the unsupported concept.
_MIN_SIGNIFICANT_WORD_LENGTH = 4

_WORD = re.compile(r"[a-z0-9]+")


def normalise_name(name: str) -> str:
    """Trim, casefold, and collapse internal whitespace for name comparison.

    Per the plan: `"Del Mar Homes"`, `"del mar homes"` and `"Del  Mar Homes "`
    must all collide. Comparison only — the ORIGINAL name (not this
    normalised form) is what gets sent upstream and shown to the user.
    """
    return _WHITESPACE_RUN.sub(" ", name.strip()).casefold()


def find_by_name(records: list[SavedSearchRecord], name: str) -> SavedSearchRecord | None:
    """Exact match (after normalisation) over an already fully-paged list.

    🔴 Deliberately never the GuestSite API's own `SearchName` filter —
    verified to be a `contains` match (`SearchName=TestSaveSearch` returned
    four records sharing that prefix), which would fire a false "that name
    is taken" whenever a new name happens to be a substring of an existing
    one. This does the exact comparison client-side instead.
    """
    target = normalise_name(name)
    for record in records:
        if normalise_name(record.name) == target:
            return record
    return None


def find_by_fingerprint(records: list[SavedSearchRecord], fingerprint: str) -> SavedSearchRecord | None:
    """The first existing record whose criteria fingerprint matches.

    Recomputes the fingerprint of each stored record's `(search_filters,
    search_mode)` rather than trusting a value cached anywhere — this is the
    entire mechanism behind requirement 4, so it always derives from the
    freshest read.
    """
    for record in records:
        if criteria_fingerprint(record.search_filters, record.search_mode) == fingerprint:
            return record
    return None


def url_matches_filters(search_url: str, search_filters: dict[str, Any]) -> bool:
    """The create-side `searchUrl` / `searchFilters` consistency check.

    ⚠️ Cannot be strict equality — a genuinely accepted real payload sent
    `homeType: ["0", "1"]` with only `homeType=1` in the URL (see
    `tests/fixtures/guestsite_dev/create_daily_request.json`). So the rule
    is asymmetric by value shape:

    * A **scalar** filter value must match its URL query parameter exactly
      (case-insensitively on both the key and the value).
    * A **list-valued** filter only requires the URL to carry AT LEAST ONE
      of its members — matching the real accepted payload above.

    🔴 A list-valued filter's URL member can itself arrive two ways,
    observed directly running a real end-to-end scenario against the live
    orchestrator: `homeType=1` (one value) in the fixture above, but
    `homeType=0,1,2` (one query PARAM holding a comma-joined value) from
    `build_saved_search_input` for a three-way selection. `parse_qs` treats
    a comma as an ordinary character, so the second shape parses to the
    single string `"0,1,2"`, not three separate values — every URL value is
    therefore also split on `,` before the overlap check, so both shapes of
    a real payload are recognised as consistent.

    The negative case this exists to catch was produced by a human during
    manual testing: `area=11` in the URL with `area: 17` in `searchFilters`.
    That mismatch — a contradictory record the upstream API itself does not
    reject — is exactly what this refuses before ever reaching GuestSite.

    Known limitation, accepted rather than engineered around: every key in
    `search_filters` is required to appear somewhere in the URL. Every
    verified real payload for this API satisfies that, but it is not a
    guarantee this API makes — see the module docstring's callers for how to
    revisit this if a legitimate filter is ever added that the URL omits.
    """
    query = parse_qs(urlparse(search_url).query, keep_blank_values=True)
    query_by_lower_key = {key.lower(): values for key, values in query.items()}

    for key, value in search_filters.items():
        url_values = query_by_lower_key.get(key.lower())
        if url_values is None:
            return False
        if isinstance(value, list):
            list_items = {str(item).strip().lower() for item in value}
            url_items = {
                token.strip().lower() for url_value in url_values for token in url_value.split(",")
            }
            if not (list_items & url_items):
                return False
        else:
            url_value = url_values[0] if url_values else ""
            if str(value).strip().lower() != url_value.strip().lower():
                return False
    return True


#: Every search created through this server must come from the property server's
#: `build_saved_search_input`, whose links all start like this. A link a model wrote by hand
#: (`/explore?mode=forSale&...`) does not, and the saved record would point at the wrong page.
REQUIRED_SEARCH_URL_PREFIX = "explore/listings/"

#: (casefolded key, how to show it). `SortBy` is required on create and the GuestSite API does not
#: default it (found 2026-08-13, commit db63868); `mode` and `status` are always set by the
#: property server. The match is case-insensitive because the API stores `SortBy` as `sortBy`.
_REQUIRED_FILTER_KEYS = (("sortby", "SortBy"), ("mode", "mode"), ("status", "status"))

_PROPERTY_SERVER_HINT = (
    "These criteria did not come from build_saved_search_input: run property_search first and "
    "pass its searchFilters, esQuery and searchUrl through unchanged."
)


def criteria_shape_problems(search_filters: dict[str, Any], search_url: str, es_query: str) -> list[str]:
    """What is missing from criteria that did not come from the property server.

    A routing miss must not become a wrong saved search. When the model builds criteria by hand
    it invents filter names, a query and a link, and this server used to accept them
    (`url_matches_filters` only checks that the link agrees with the filters, and a hand-built
    pair agrees with itself). The API then refused the save with `SortBy is required`, or worse,
    a default would have saved an invented search.

    Deliberately small: it checks the SHAPE the property server always produces, and does not
    copy that server's filter vocabulary, so the two repos cannot drift apart on field names.
    Returns an empty list when the criteria look right.
    """
    problems: list[str] = []
    present = {str(key).casefold(): value for key, value in search_filters.items()}
    for key, label in _REQUIRED_FILTER_KEYS:
        if present.get(key) in (None, "", [], {}):
            problems.append(f"searchFilters.{label} is missing")
    if not search_url.startswith(REQUIRED_SEARCH_URL_PREFIX):
        problems.append(f"searchUrl must start with {REQUIRED_SEARCH_URL_PREFIX}")
    try:
        query = json.loads(es_query)
    except (TypeError, ValueError):
        query = None
    if not isinstance(query, dict) or not isinstance(query.get("bool"), dict):
        problems.append("esQuery must be a JSON object with a bool query")
    return problems


def criteria_shape_message(problems: list[str]) -> str:
    """The message the model reads when `criteria_shape_problems` found something."""
    return f"{'; '.join(problems)}. {_PROPERTY_SERVER_HINT}"


def mentions_unsupported_filter(name: str, unsupported_filters: list[str]) -> bool:
    """True if `name` appears to reference something in `unsupported_filters`.

    🔴 The highest-value naming rule in this module: a generated name like
    "Del Mar Theater Homes" asserts a constraint ("home theater") we never
    actually applied, and it outlives the template's "not included" line by
    the length of however long the user keeps the search. Word-overlap, not
    substring containment, because a naive `"home theater" in name.lower()`
    check misses reordered phrasing — the exact test case that matters here
    has "home theater" as the unsupported filter and "Del Mar Theater Homes"
    (word order reversed, and pluralised) as the name.

    Short/common words are excluded (see `_STOPWORDS` and
    `_MIN_SIGNIFICANT_WORD_LENGTH`) so a filter phrase like "with a view"
    does not flag every name containing "with".
    """
    name_words = set(_WORD.findall(name.lower()))
    for phrase in unsupported_filters:
        significant_words = [
            word
            for word in _WORD.findall(phrase.lower())
            if word not in _STOPWORDS and len(word) >= _MIN_SIGNIFICANT_WORD_LENGTH
        ]
        if any(word in name_words for word in significant_words):
            return True
    return False


def fallback_name(
    criteria_summary: str, *, max_length: int, unsupported_filters: list[str] | None = None
) -> str:
    """The deterministic name used after naming has failed twice.

    Built from `criteriaSummary` — the human-readable summary the model
    supplies, not the wire-level `searchFilters` — so the result reads as
    "Del Mar Search", never as raw filter codes like `area` or `11`. Plain
    and deterministic on purpose: this path exists specifically so a test
    can assert its output exactly, and so a name generation loop the model
    keeps getting wrong has a guaranteed exit that a user can still read.

    🔴 `unsupported_filters` is re-checked here too, not just on the
    generated candidates this function replaces. Without this, a fallback
    built purely from `criteriaSummary` could reintroduce the exact defect
    `mentions_unsupported_filter` exists to prevent — e.g. a summary that
    itself says "...with a home theater" for an unsupported `homeType`
    filter. Any significant word shared with an unsupported filter phrase is
    dropped from the summary before the fallback is built, rather than
    rejecting the fallback outright — this path has no further escalation
    left, so it must always produce *something* usable.
    """
    base = criteria_summary.strip()
    if unsupported_filters:
        forbidden_words = {
            word
            for phrase in unsupported_filters
            for word in _WORD.findall(phrase.lower())
            if word not in _STOPWORDS and len(word) >= _MIN_SIGNIFICANT_WORD_LENGTH
        }
        if forbidden_words:
            kept = [
                token
                for token in base.split()
                if "".join(_WORD.findall(token.lower())) not in forbidden_words
            ]
            base = " ".join(kept).strip()
    candidate = f"{base} Search" if base else "Saved Search"
    return candidate[:max_length]


def dedupe_fallback_name(
    name: str,
    records: list[SavedSearchRecord],
    *,
    max_length: int,
    avoid_names: tuple[str, ...] = (),
) -> str:
    """Disambiguate `name` against `records` by appending a numeric suffix.

    Only reached after two regeneration attempts already failed and
    `fallback_name` produced the guaranteed, deterministic exit -- if even
    that name collides with something already saved (two structurally
    different searches can produce the same `criteriaSummary`-derived
    fallback), append the smallest ` (N)` suffix that clears the collision
    now, at propose time, instead of returning `status: ready` with a name
    that would only fail later, at confirm time, as `name_exists`.

    `avoid_names` covers names that are not in `records` at all -- namely,
    an update's OWN current name, which `update_saved_search` deliberately
    excludes from `records` (it is not a collision with a DIFFERENT search)
    but which this fallback must still not coincidentally reproduce, or a
    genuine rename would silently collapse into a no-op.
    """
    avoid = {normalise_name(n) for n in avoid_names}

    def _taken(candidate: str) -> bool:
        return find_by_name(records, candidate) is not None or normalise_name(candidate) in avoid

    if not _taken(name):
        return name
    suffix_n = 2
    while True:
        suffix = f" ({suffix_n})"
        # 🔴 Clamped to 0 -- a negative slice index doesn't raise, it slices
        # from the wrong end, silently producing a confusing (but
        # non-crashing) name if `max_length` is ever configured small
        # enough that a multi-digit suffix (e.g. " (10)") would overrun it.
        candidate = name[: max(0, max_length - len(suffix))] + suffix
        if not _taken(candidate):
            return candidate
        suffix_n += 1


__all__ = [
    "REQUIRED_SEARCH_URL_PREFIX",
    "criteria_shape_message",
    "criteria_shape_problems",
    "dedupe_fallback_name",
    "fallback_name",
    "find_by_fingerprint",
    "find_by_name",
    "mentions_unsupported_filter",
    "normalise_name",
    "url_matches_filters",
]
