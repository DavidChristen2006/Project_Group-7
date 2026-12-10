"""Fetch daily historical option quotes from LSEG as a fallback.

Provides the latest valid bid/ask quote of an option contract and fills
missing current quotes of an option table with recent historical ones.
Historical outputs are research estimates, not executable orders.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

import pandas as pd
import lseg.data as ld
import time


def get_latest_option_quote(option_ric, count=10):
    """Get the latest valid daily bid/ask quote of an option from LSEG.

    Args:
        option_ric: Reuters Instrument Code of the option contract.
        count: Number of recent daily observations to retrieve.

    Returns:
        dict | None: RIC, date, BID, ASK, MID and SPREAD of the latest valid
        quote, or None if no valid quote exists.
    """
    history_df = ld.get_history(
        universe=option_ric,
        fields=["BID", "ASK"],
        interval="daily",
        count=count
    )

    if history_df is None or history_df.empty:
        return None

    history_df = history_df.copy()

    history_df["BID"] = pd.to_numeric(
        history_df["BID"], errors="coerce"
    )

    history_df["ASK"] = pd.to_numeric(
        history_df["ASK"], errors="coerce"
    )

    valid_quotes = history_df[
        history_df["BID"].notna()
        & history_df["ASK"].notna()
        & (history_df["BID"] >= 0)
        & (history_df["ASK"] > 0)
        & (history_df["ASK"] >= history_df["BID"])
    ]

    if valid_quotes.empty:
        return None

    latest_date = valid_quotes.index.max()
    latest = valid_quotes.loc[latest_date]

    return {
        "RIC": option_ric,
        "Date": pd.Timestamp(latest_date).date(),
        "BID": float(latest["BID"]),
        "ASK": float(latest["ASK"]),
        "MID": float(
            (latest["BID"] + latest["ASK"]) / 2
        ),
        "SPREAD": float(
            latest["ASK"] - latest["BID"]
        )
    }

def fill_historical_option_quotes(
    options,
    batch_size=25,
    count=5,
    max_age_days=7
):
    """Fill missing current option quotes with recent historical quotes.

    Rows without a valid current bid/ask are completed with the latest valid
    daily quote no older than max_age_days (batch retrieval, with individual
    retries if a batch fails). Filled rows are marked in "QuoteSource" and
    "QuoteDate".

    Args:
        options: Option table with "RIC", "BID" and "ASK" columns.
        batch_size: Number of contracts per LSEG history request.
        count: Number of recent daily observations to retrieve.
        max_age_days: Maximum age of an accepted historical quote in days.

    Returns:
        pandas.DataFrame: Copy of the table with filled quotes and the added
        columns "QuoteSource" ("Current" or "Historical") and "QuoteDate".

    Notes:
        Errors of a batch request are printed and the batch is retried contract
        by contract; they are not raised.
    """
    result = options.copy()

    if result.empty:
        return result

    result["BID"] = pd.to_numeric(
        result["BID"], errors="coerce"
    )
    result["ASK"] = pd.to_numeric(
        result["ASK"], errors="coerce"
    )

    valid_current = (
        result["BID"].notna()
        & result["ASK"].notna()
        & (result["BID"] >= 0)
        & (result["ASK"] > 0)
        & (result["ASK"] >= result["BID"])
    )

    result["QuoteSource"] = "Current"
    result["QuoteDate"] = pd.NaT

    missing_rics = (
        result.loc[~valid_current, "RIC"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if not missing_rics:
        return result

    historical_quotes = {}
    today = pd.Timestamp.now(tz="UTC").normalize()

    for i in range(0, len(missing_rics), batch_size):
        batch = missing_rics[i:i + batch_size]

        try:
            history = ld.get_history(
                universe=batch,
                fields=["BID", "ASK"],
                interval="daily",
                count=count
            )

            if history is None or history.empty:
                continue

            for ric in batch:
                if isinstance(history.columns, pd.MultiIndex):
                    try:
                        if ric in history.columns.get_level_values(0):
                            quotes = history.xs(
                                ric, axis=1, level=0
                            )
                        elif ric in history.columns.get_level_values(1):
                            quotes = history.xs(
                                ric, axis=1, level=1
                            )
                        else:
                            continue
                    except KeyError:
                        continue

                elif len(batch) == 1:
                    quotes = history.copy()

                else:
                    raise ValueError(
                        "Unexpected multi-RIC history format: "
                        f"{history.columns.tolist()}"
                    )

                if not {"BID", "ASK"}.issubset(quotes.columns):
                    continue

                quotes = quotes[["BID", "ASK"]].copy()
                quotes["BID"] = pd.to_numeric(
                    quotes["BID"], errors="coerce"
                )
                quotes["ASK"] = pd.to_numeric(
                    quotes["ASK"], errors="coerce"
                )

                quotes = quotes[
                    (quotes["BID"] >= 0)
                    & (quotes["ASK"] > 0)
                    & (quotes["ASK"] >= quotes["BID"])
                ].sort_index()

                if quotes.empty:
                    continue

                latest_date = pd.Timestamp(
                    quotes.index[-1]
                ).normalize()

                quote_date_utc = (
                    latest_date.tz_localize("UTC")
                    if latest_date.tzinfo is None
                    else latest_date.tz_convert("UTC")
                )

                age_days = (today - quote_date_utc).days

                if age_days < 0 or age_days > max_age_days:
                    continue

                latest = quotes.iloc[-1]

                historical_quotes[ric] = {
                    "BID": float(latest["BID"]),
                    "ASK": float(latest["ASK"]),
                    "Date": latest_date
                }

        except Exception as exc:
            print(
                f"Historical quote batch {i // batch_size + 1} "
                f"failed: {exc}"
            )

            print("Retrying contracts individually...")

            for ric in batch:
                try:
                    quote = get_latest_option_quote(
                        option_ric=ric,
                        count=count
                    )

                    if quote is None:
                        continue

                    quote_date = pd.Timestamp(
                        quote["Date"]
                    ).normalize()

                    quote_date_utc = quote_date.tz_localize("UTC")

                    age_days = (
                        today - quote_date_utc
                    ).days

                    if (
                        age_days < 0
                        or age_days > max_age_days
                    ):
                        continue

                    historical_quotes[ric] = {
                        "BID": quote["BID"],
                        "ASK": quote["ASK"],
                        "Date": quote_date
                    }

                except Exception as individual_exc:
                    print(
                        f"Skipping {ric}: "
                        f"{individual_exc}"
                    )

                time.sleep(0.35)

    updated = 0

    for idx in result.index[~valid_current]:
        ric = str(result.at[idx, "RIC"])
        quote = historical_quotes.get(ric)

        if quote is None:
            continue

        result.at[idx, "BID"] = quote["BID"]
        result.at[idx, "ASK"] = quote["ASK"]
        result.at[idx, "QuoteDate"] = quote["Date"]
        result.at[idx, "QuoteSource"] = "Historical"

        updated += 1

    print(
        f"Historical quote fallback: "
        f"{updated}/{len(missing_rics)} contracts updated"
    )

    return result