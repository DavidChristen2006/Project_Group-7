
"""Resolve ordinary stock and ETF tickers to LSEG RICs.

Known mappings are used directly.
Unknown tickers are resolved through LSEG Discovery.
Ambiguous results require an explicit RIC.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

from __future__ import annotations

import argparse
import re

import pandas as pd


# These two mappings have already worked in this project.
PINNED_RICS = {
    "NVDA": "NVDA.O",
    "SPY": "SPY.P",
}

SYMBOL_PATTERN = re.compile(
    r"[A-Z0-9][A-Z0-9-]{0,14}\Z"
)

RICH_SELECT = (
    "RIC,TickerSymbol,DocumentTitle,ExchangeName,"
    "ExchangeCode,RCSExchangeCountryLeaf,AssetState,"
    "IsPrimaryRIC,RCSAssetCategoryLeaf"
)

BASIC_SELECT = (
    "RIC,TickerSymbol,DocumentTitle"
)


class TickerLookupError(ValueError):
    """ Signal invalid ticker input, failed discovery, or unresolved candidates.

    Raised when instrument lookup cannot provide an acceptable,
    unambiguous result."""


def _is_true(value) -> bool:
    """Handle the internal is true step.

    Args:
        value: Input to the _is_true operation.

    Returns:
        Computed result or status for the caller.
    """
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def normalize_candidates(
    ticker: str,
    raw_frames: list[pd.DataFrame],
) -> pd.DataFrame:
    """Normalize, filter, and deduplicate instrument search results.

    Ignore None and empty responses. Require RIC and TickerSymbol
    columns and fill missing optional metadata columns with pd.NA.

    Strip RIC whitespace and normalize candidate ticker symbols to
    uppercase. Retain exact ticker matches with nonempty RICs and
    AssetState values of AC, ACTIVE, or missing.

    Derive primary-listing and US-exchange flags. Sort US listings first,
    then primary listings, then RIC alphabetically, and retain one row
    per RIC.

    Args:
        ticker (str): Already normalized, uppercase ticker to match.
        raw_frames (list[pd.DataFrame]): Search response tables.
            None and empty entries are ignored.

    Returns:
        pd.DataFrame: Canonical instrument metadata with "_primary"
            and "_usa" boolean flags and a reset index. If no nonempty
            responses are supplied, returns an empty table containing
            only the canonical metadata columns.
    """

    columns = [
        "RIC",
        "TickerSymbol",
        "DocumentTitle",
        "ExchangeName",
        "ExchangeCode",
        "RCSExchangeCountryLeaf",
        "AssetState",
        "IsPrimaryRIC",
        "RCSAssetCategoryLeaf",
    ]

    parts = []

    for raw in raw_frames:

        if raw is None or raw.empty:
            continue

        if not {
            "RIC",
            "TickerSymbol",
        }.issubset(raw.columns):
            raise TickerLookupError(
                "LSEG search response omitted RIC "
                "or TickerSymbol columns."
            )

        piece = raw.copy()

        for column in columns:
            if column not in piece.columns:
                piece[column] = pd.NA

        parts.append(
            piece[columns]
        )

    if not parts:
        return pd.DataFrame(
            columns=columns
        )

    result = pd.concat(
        parts,
        ignore_index=True,
    )

    result["RIC"] = (
        result["RIC"]
        .astype("string")
        .str.strip()
    )

    result["TickerSymbol"] = (
        result["TickerSymbol"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    exact_match = (
        result["TickerSymbol"]
        .eq(ticker)
        .fillna(False)
    )

    has_ric = (
        result["RIC"].notna()
        & result["RIC"].ne("").fillna(False)
    )

    result = result.loc[
        exact_match & has_ric
    ].copy()

    # AC is LSEG's active-asset state.
    # If state metadata is unavailable,
    # retain the candidate for further review.
    state = (
        result["AssetState"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    active = (
        state.isna()
        | state.isin(
            ["AC", "ACTIVE"]
        )
    )

    result = result.loc[
        active
    ].copy()

    result["_primary"] = (
        result["IsPrimaryRIC"]
        .map(_is_true)
    )

    country = (
        result["RCSExchangeCountryLeaf"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    result["_usa"] = country.isin(
        [
            "united states",
            "united states of america",
            "usa",
            "us",
        ]
    )

    # A security may appear in both Equity Quotes
    # and Fund Quotes. Keep only one row per RIC.
    result = (
        result.sort_values(
            ["_usa", "_primary", "RIC"],
            ascending=[False, False, True],
        )
        .drop_duplicates("RIC")
        .reset_index(drop=True)
    )

    return result


def choose_ric(
    ticker: str,
    candidates: pd.DataFrame,
) -> str:
    """Select an instrument using US-listing preferences.

    Prefer a single primary US listing, followed by a single US listing.
    Also accept a sole candidate when its exchange country is missing.
    Otherwise, report the unresolved lookup with up to 12 suggestions.

    Args:
        ticker (str): Ticker used in lookup error messages.
        candidates (pd.DataFrame): Normalized candidates containing
            "_usa", "_primary", "RIC", "RCSExchangeCountryLeaf",
            and "ExchangeName" when nonempty.

    Returns:
        str: RIC of the selected instrument.
"""

    if candidates.empty:
        raise TickerLookupError(
            f"No exact active LSEG match for '{ticker}'. "
            "Enter a full LSEG RIC."
        )

    us_candidates = candidates.loc[
        candidates["_usa"]
    ]

    primary_us = us_candidates.loc[
        us_candidates["_primary"]
    ]

    if len(primary_us) == 1:
        return str(
            primary_us.iloc[0]["RIC"]
        )

    if len(us_candidates) == 1:
        return str(
            us_candidates.iloc[0]["RIC"]
        )

    # Metadata can be incomplete. Permit a single
    # otherwise unambiguous result when its exchange
    # country is not supplied.
    if len(candidates) == 1:

        only = candidates.iloc[0]

        if pd.isna(
            only["RCSExchangeCountryLeaf"]
        ):
            return str(
                only["RIC"]
            )

    # Ambiguous tickers must not be guessed.
    suggestions = []

    for _, row in candidates.head(12).iterrows():

        exchange = row["ExchangeName"]

        if pd.isna(exchange):
            exchange = "exchange unknown"

        suggestions.append(
            f"{row['RIC']} ({exchange})"
        )

    raise TickerLookupError(
        f"Ticker '{ticker}' has multiple or "
        "unconfirmed US listings. "
        "Enter a full RIC from these candidates: "
        + "; ".join(suggestions)
    )


def search_lseg_ticker(
    ticker: str,
) -> pd.DataFrame:
    """Search LSEG equity and fund quotes for an exact ticker match.

    Open an LSEG session and request up to 100 results per quote view.
    Try RICH_SELECT first, falling back to BASIC_SELECT if the request
    fails or returns an unexpected response type.

    Collect successful responses, close the session after the search
    attempts, and normalize the candidate tables.

    Args:
        ticker (str): Ticker inserted into the exact TickerSymbol filter.

    Returns:
        pd.DataFrame: Normalized instrument candidates. May be empty
            when successful searches produce no qualifying matches.
    """

    import lseg.data as ld

    frames = []
    errors = []
    successful_searches = 0

    ld.open_session()

    try:

        views = (
            ld.discovery.Views.EQUITY_QUOTES,
            ld.discovery.Views.FUND_QUOTES,
        )

        for view in views:

            # Some entitlements or views may not support
            # all metadata fields. Use a minimal fallback.
            for fields in (
                RICH_SELECT,
                BASIC_SELECT,
            ):

                try:
                    response = ld.discovery.search(
                        view=view,
                        filter=(
                            f"TickerSymbol eq '{ticker}'"
                        ),
                        select=fields,
                        top=100,
                    )

                    if (
                        response is not None
                        and not isinstance(
                            response,
                            pd.DataFrame,
                        )
                    ):
                        raise TypeError(
                            "Expected a pandas DataFrame "
                            "from LSEG Discovery."
                        )

                except Exception as exc:

                    errors.append(
                        f"{view}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                    continue

                successful_searches += 1

                if response is not None:
                    frames.append(response)

                break

    finally:
        ld.close_session()

    if successful_searches == 0:
        raise TickerLookupError(
            "LSEG instrument discovery failed. "
            + " | ".join(errors[-2:])
        )

    if errors and not any(
        not frame.empty
        for frame in frames
    ):
        raise TickerLookupError(
            "No usable instrument matches and "
            "at least one discovery request failed. "
            + " | ".join(errors[-2:])
        )

    return normalize_candidates(
        ticker,
        frames,
    )


def resolve_lseg_ric(
    user_symbol: str,
) -> str:
    """Resolve a friendly ticker or accept an explicitly supplied RIC.

    Strip whitespace and uppercase the input. Return a PINNED_RICS
    mapping when available. Otherwise, accept symbols containing "."
    or "^" directly without verifying their existence through discovery.

    Validate remaining ticker formats, search LSEG, and select a candidate.

    Args:
        user_symbol (str): Ticker symbol or full LSEG RIC.

    Returns:
        str: Pinned RIC, normalized explicit RIC, or discovered RIC.
    """

    symbol = user_symbol.strip().upper()

    if not symbol:
        raise TickerLookupError(
            "Please enter a ticker symbol."
        )

    # Use confirmed project mappings.
    if symbol in PINNED_RICS:
        return PINNED_RICS[symbol]

    # Already specified as a full LSEG RIC.
    if "." in symbol or "^" in symbol:
        return symbol

    if not SYMBOL_PATTERN.fullmatch(
        symbol
    ):
        raise TickerLookupError(
            "Unsupported ticker format. "
            "Enter a full LSEG RIC if needed."
        )

    candidates = search_lseg_ticker(
        symbol
    )

    return choose_ric(
        symbol,
        candidates,
    )


def main() -> None:
    """Resolve command-line symbols and print their LSEG RICs.

    Process each supplied symbol independently. Print either its resolved
    RIC or a handled TickerLookupError, then continue to the next symbol.
    Other exceptions propagate.

    Args:
        None. Inputs are supplied through command-line arguments.

    Command-line arguments:
        symbols (list[str]): Required positional argument containing
            one or more ticker symbols or full LSEG RICs.
    """
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "symbols",
        nargs="+",
        help="Tickers or full LSEG RICs",
    )

    args = parser.parse_args()

    print(
        "\n--- LSEG TICKER RESOLUTION ---"
    )

    for symbol in args.symbols:

        try:
            ric = resolve_lseg_ric(
                symbol
            )

            print(
                f"{symbol.upper()} -> {ric}"
            )

        except TickerLookupError as exc:

            print(
                f"{symbol.upper()} -> ERROR: {exc}"
            )


if __name__ == "__main__":
    main()
