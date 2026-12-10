"""Select, price and rank LSEG option contracts for hedging.

Retrieves option chains for an underlying, adds quotes and locally
computed Black-Scholes-Merton analytics, filters illiquid contracts and
ranks puts and calls by strike, delta, expiry, spread and premium.
Historical outputs are research estimates, not executable orders.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

import lseg.data as ld
import pandas as pd

from analytics.options_math import calculate_option_analytics
from lseg_api.pricing import get_delayed_streaming_snapshot


def get_option_chain(
    underlying_ric,
    minimum_strike=None,
    maximum_strike=None,
    max_results=2000
):
    """Search LSEG for the option contracts of an underlying.

    Optionally limits the strike range and orders the result by expiry date
    and strike.

    Args:
        underlying_ric (str): RIC of the underlying stock.
        minimum_strike (float | None): Lowest strike to include.
        maximum_strike (float | None): Highest strike to include.
        max_results (int): Maximum number of contracts requested.

    Returns:
        pd.DataFrame: Contracts with RIC, call/put type, strike, expiry date,
            underlying RIC and exchange name.
    """
    filters = [
        "SearchAllCategoryv2 eq 'Options'",
        f"UnderlyingQuoteRIC eq '{underlying_ric}'"
    ]

    if minimum_strike is not None:
        filters.append(
            f"StrikePrice ge {float(minimum_strike):.6f}"
        )

    if maximum_strike is not None:
        filters.append(
            f"StrikePrice le {float(maximum_strike):.6f}"
        )

    filter_string = " and ".join(filters)

    options = ld.discovery.search(
        view=ld.discovery.Views.EQUITY_QUOTES,
        top=max_results,
        filter=filter_string,
        select=(
            "RIC, "
            "CallPutOption, "
            "StrikePrice, "
            "ExpiryDate, "
            "UnderlyingQuoteRIC, "
            "ExchangeName"
        ),
        order_by=(
            "ExpiryDate asc, "
            "StrikePrice asc"
        )
    )

    return options


def select_put_option(
    options,
    current_price,
    hedge_horizon_days,
    target_strike_pct=0.90
):
    """Select the put closest to a target strike at the horizon expiry.

    The horizon in trading sessions is converted to calendar days (365/252)
    from today. Among puts expiring on or after that date, the one with the
    smallest expiry distance and then the smallest strike distance from
    ``current_price * target_strike_pct`` is returned.

    Args:
        options (pd.DataFrame): Option contracts with call/put type, expiry
            date and strike.
        current_price (float): Current price of the underlying.
        hedge_horizon_days (int): Hedge horizon in trading sessions.
        target_strike_pct (float): Target strike as a share of the price.

    Returns:
        pd.Series: The selected put contract.

    Raises:
        ValueError: If no put expires on or after the horizon.
    """
    data = options.copy()

    data = data[
        data["CallPutOption"] == "Put"
    ].copy()

    data["ExpiryDate"] = pd.to_datetime(
        data["ExpiryDate"]
    )

    target_expiry = (
        pd.Timestamp.today().normalize()
        + pd.Timedelta(
            days=round(
                hedge_horizon_days
                * 365
                / 252
            )
        )
    )

    data = data[
        data["ExpiryDate"]
        >= target_expiry
    ].copy()

    if data.empty:
        raise ValueError(
            "No put option was found with "
            "an expiry on or after the "
            "hedge horizon."
        )

    target_strike = (
        current_price
        * target_strike_pct
    )

    data["Expiry Distance"] = (
        data["ExpiryDate"]
        - target_expiry
    ).abs()

    data["Strike Distance"] = (
        data["StrikePrice"]
        - target_strike
    ).abs()

    data = data.sort_values(
        by=[
            "Expiry Distance",
            "Strike Distance"
        ]
    )

    return data.iloc[0]



def add_option_market_data(options, batch_size=50):
    """Retrieve BID, ASK and the UTC quote time for option contracts.

    ``QUOTIM`` is a UTC time of day, not a complete datetime.
    ``QuoteRetrievedUTC`` records when the local snapshot returned. If
    ``QUOTIM`` is unsupported, BID and ASK are still retrieved. Failed
    batches are skipped.

    Args:
        options (pd.DataFrame): Contracts with a ``RIC`` column.
        batch_size (int): Number of RICs requested at once.

    Returns:
        pd.DataFrame: The contracts with ``BID``, ``ASK``, ``QUOTIM`` and
            ``QuoteRetrievedUTC``; missing values are NA.
    """
    from datetime import datetime, timezone

    option_rics = (
        options["RIC"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    parts = []

    for start in range(0, len(option_rics), batch_size):

        batch = option_rics[start:start + batch_size]

        try:
            try:
                raw = get_delayed_streaming_snapshot(
                    universe=batch,
                    fields=["BID", "ASK", "QUOTIM"],
                )

            except Exception as optional_error:
                print(
                    "QUOTIM unavailable; using BID/ASK only: "
                    f"{optional_error}"
                )

                raw = get_delayed_streaming_snapshot(
                    universe=batch,
                    fields=["BID", "ASK"],
                )

            retrieved_at = (
                datetime.now(timezone.utc).isoformat()
            )

            if raw is None or raw.empty:
                continue

            frame = raw.copy()

            if "Instrument" not in frame.columns:
                continue

            frame = frame.rename(
                columns={"Instrument": "RIC"}
            )

            frame["RIC"] = (
                frame["RIC"]
                .astype(str)
                .str.lstrip("/")
            )

            if not {
                "RIC",
                "BID",
                "ASK",
            }.issubset(frame.columns):
                continue

            if "QUOTIM" not in frame.columns:
                frame["QUOTIM"] = pd.NA

            frame["QuoteRetrievedUTC"] = retrieved_at

            parts.append(
                frame[
                    [
                        "RIC",
                        "BID",
                        "ASK",
                        "QUOTIM",
                        "QuoteRetrievedUTC",
                    ]
                ]
            )

        except Exception as exc:
            print(
                f"Option quote batch failed: {exc}"
            )

    if not parts:
        result = options.copy()

        for column in (
            "BID",
            "ASK",
            "QUOTIM",
            "QuoteRetrievedUTC",
        ):
            result[column] = pd.NA

        return result

    market_data = (
        pd.concat(
            parts,
            ignore_index=True,
        )
        .drop_duplicates(
            subset="RIC",
            keep="first",
        )
    )

    return options.merge(
        market_data,
        on="RIC",
        how="left",
    )


def add_option_analytics(
    options,
    current_price,
    risk_free_rate,
    dividend_yield
):
    """Add implied volatility and Greeks calculated locally.

    Uses the mid of bid and ask and a Black-Scholes-Merton calculation.
    Contracts that are expired, have invalid quotes or fail the calculation
    are skipped. Adds ``Implied Volatility``, ``Delta``, ``Gamma``,
    ``Theta``, ``Vega`` and ``Analytics Source``.

    Args:
        options (pd.DataFrame): Contracts with BID, ASK, expiry date, strike
            and call/put type.
        current_price (float): Current price of the underlying.
        risk_free_rate (float): Risk-free interest rate.
        dividend_yield (float): Dividend yield of the underlying.

    Returns:
        pd.DataFrame: Contracts with valid analytics, or an empty table with
            the same columns if none qualify.
    """
    results = []

    valuation_date = pd.Timestamp.today().normalize()

    for _, row in options.iterrows():
        option = row.copy()
        ric = option["RIC"]

        try:
            expiry_date = pd.Timestamp(
                option["ExpiryDate"]
            ).normalize()

            calendar_days = (
                expiry_date - valuation_date
            ).days

            if calendar_days <= 0:
                continue

            bid = float(option["BID"])
            ask = float(option["ASK"])

            if (
                not pd.notna(bid)
                or not pd.notna(ask)
                or bid <= 0
                or ask <= 0
                or ask < bid
            ):
                continue

            option_price = (bid + ask) / 2
            time_to_expiry = calendar_days / 365

            local_analytics = calculate_option_analytics(
                option_type=option["CallPutOption"],
                option_price=option_price,
                stock_price=float(current_price),
                strike=float(option["StrikePrice"]),
                time_to_expiry=time_to_expiry,
                risk_free_rate=float(risk_free_rate),
                dividend_yield=float(dividend_yield)
            )

            required_fields = [
                "Implied Volatility",
                "Delta",
                "Gamma",
                "Theta",
                "Vega"
            ]

            if not all(
                pd.notna(local_analytics[field])
                for field in required_fields
            ):
                continue

            for field in required_fields:
                option[field] = float(
                    local_analytics[field]
                )

            option["Analytics Source"] = "Local BSM"

            results.append(option)

        except Exception as error:
            print(
                f"Skipping {ric}: "
                f"local analytics failed: {error}"
            )

    if not results:
        return options.iloc[0:0].copy()

    return pd.DataFrame(results)

def filter_liquid_options(
    options,
    max_spread_pct=0.10
):
    """Keep options with valid quotes and a narrow bid-ask spread.

    Requires a positive bid and ask and adds ``Mid Price``,
    ``Bid-Ask Spread`` and ``Spread %`` (spread divided by mid price).

    Args:
        options (pd.DataFrame): Contracts with ``BID`` and ``ASK``.
        max_spread_pct (float): Largest accepted spread as a share of the
            mid price (0.10 means 10 %).

    Returns:
        pd.DataFrame: The liquid contracts with the added columns.
    """
    data = options.copy()

    data = data[
        data["BID"].notna()
        & data["ASK"].notna()
        & (data["BID"] > 0)
        & (data["ASK"] > 0)
    ].copy()

    data["Mid Price"] = (
        data["BID"]
        + data["ASK"]
    ) / 2

    data["Bid-Ask Spread"] = (
        data["ASK"]
        - data["BID"]
    )

    data["Spread %"] = (
        data["Bid-Ask Spread"]
        / data["Mid Price"]
    )

    data = data[
        data["Spread %"]
        <= max_spread_pct
    ].copy()

    return data

def rank_put_options(
    options,
    current_price,
    hedge_horizon_days,
    target_strike_pct,
    target_delta,
    selection_mode="balanced"):
    """Rank puts by closeness to the target strike, delta, expiry and cost.

    Only puts expiring on or after the horizon (trading sessions converted
    to calendar days) are used. A score, where lower is better, combines the
    distances to the target strike, delta and expiry with the spread and
    the premium (ask divided by price). ``selection_mode`` sets the weights.

    Args:
        options (pd.DataFrame): Contracts with analytics, ``ASK`` and
            ``Spread %``.
        current_price (float): Current price of the underlying.
        hedge_horizon_days (int): Hedge horizon in trading sessions.
        target_strike_pct (float): Target strike as a share of the price.
        target_delta (float): Target delta of the put.
        selection_mode (str): "strike", "delta" or "balanced".

    Returns:
        pd.DataFrame: Puts sorted by ``Selection Score``, best first.

    Raises:
        ValueError: If no put expires on or after the horizon, or the mode
            is not valid.
    """
    data = options.copy()

    data = data[data["CallPutOption"] == "Put"]

    data["ExpiryDate"] = pd.to_datetime(data["ExpiryDate"])

    target_expiry = (
        pd.Timestamp.today().normalize()
        + pd.Timedelta(days=round(hedge_horizon_days * 365 / 252)))

    data = data[data["ExpiryDate"] >= target_expiry]

    if data.empty:
        raise ValueError("No valid put options remain after expiry filtering.")

    target_strike = current_price * target_strike_pct

    data["Expiry Distance Days"] = (data["ExpiryDate"] - target_expiry).dt.days

    data["Strike Distance %"] = (abs(data["StrikePrice"] - target_strike) / current_price)

    data["Delta Distance"] = (data["Delta"] - target_delta).abs()

    data["Premium %"] = (data["ASK"] / current_price)

    if selection_mode == "strike":
        data["Selection Score"] = (
            data["Strike Distance %"] * 10
            + data["Expiry Distance Days"] / 30
            + data["Spread %"] * 5
            + data["Premium %"] * 5)

    elif selection_mode == "delta":
        data["Selection Score"] = (
            data["Delta Distance"] * 10
            + data["Expiry Distance Days"] / 30
            + data["Spread %"] * 5
            + data["Premium %"] * 5)

    elif selection_mode == "balanced":
        data["Selection Score"] = (
            data["Strike Distance %"] * 10
            + data["Delta Distance"] * 2
            + data["Expiry Distance Days"] / 30
            + data["Spread %"] * 5
            + data["Premium %"] * 10)

    else:
        raise ValueError("selection_mode must be 'strike', 'delta', or 'balanced'.")

    return data.sort_values(by="Selection Score")

def rank_call_options(
    options,
    current_price,
    hedge_horizon_days,
    target_strike_pct=1.10,
    target_delta=0.25):
    """Rank calls by closeness to the target strike and delta.

    Only calls expiring on or after the horizon (trading sessions converted
    to calendar days) are used. The score, where lower is better, combines
    the distances to the target expiry, strike and delta with the spread.

    Args:
        options (pd.DataFrame): Contracts with analytics, ``BID`` and
            ``Spread %``.
        current_price (float): Current price of the underlying.
        hedge_horizon_days (int): Hedge horizon in trading sessions.
        target_strike_pct (float): Target strike as a share of the price.
        target_delta (float): Target delta of the call.

    Returns:
        pd.DataFrame: Calls sorted by ``Selection Score``, best first.

    Raises:
        ValueError: If no call expires on or after the horizon.
    """
    data = options.copy()

    data = data[data["CallPutOption"] == "Call"]

    data["ExpiryDate"] = pd.to_datetime(data["ExpiryDate"])

    target_expiry = (pd.Timestamp.today().normalize() + pd.Timedelta(days=round(hedge_horizon_days * 365 / 252)))

    data = data[data["ExpiryDate"] >= target_expiry]

    if data.empty:
        raise ValueError("No valid call options remain after expiry filtering.")

    target_strike = current_price * target_strike_pct

    data["Expiry Distance Days"] = (data["ExpiryDate"] - target_expiry).dt.days

    data["Strike Distance %"] = ((data["StrikePrice"] - target_strike).abs() / current_price)

    data["Delta Distance"] = (data["Delta"] - target_delta).abs()

    data["Premium %"] = (data["BID"] / current_price)

    data["Selection Score"] = (
        data["Expiry Distance Days"] / 30
        + data["Strike Distance %"] * 10
        + data["Spread %"] * 5
        + data["Delta Distance"] * 2)

    data = data.sort_values(by="Selection Score")

    return data

def rank_call_options_same_expiry(
    options,
    current_price,
    expiry_date,
    target_strike_pct=1.10,
    target_delta=0.25,
    selection_mode="balanced"):
    """Rank calls that expire on the same date as the selected put.

    The score, where lower is better, combines the distances to the target
    strike and delta with the spread and the premium (bid divided by
    price). ``selection_mode`` sets the weights.

    Args:
        options (pd.DataFrame): Contracts with analytics, ``BID`` and
            ``Spread %``.
        current_price (float): Current price of the underlying.
        expiry_date: Expiry date the calls must have.
        target_strike_pct (float): Target strike as a share of the price.
        target_delta (float): Target delta of the call.
        selection_mode (str): "strike", "delta" or "balanced".

    Returns:
        pd.DataFrame: Calls sorted by ``Selection Score``, best first.

    Raises:
        ValueError: If no call has that expiry or the mode is not valid.
    """
    data = options.copy()

    data = data[data["CallPutOption"] == "Call"]

    data["ExpiryDate"] = pd.to_datetime(data["ExpiryDate"])

    data = data[data["ExpiryDate"] == pd.to_datetime(expiry_date)]

    if data.empty:
        raise ValueError("No call options were found with the same expiry as the selected put.")

    target_strike = current_price * target_strike_pct

    data["Strike Distance %"] = (
        (data["StrikePrice"] - target_strike).abs()
        / current_price
    )

    data["Delta Distance"] = (
        data["Delta"] - target_delta
    ).abs()

    data["Premium %"] = (
        data["BID"] / current_price
    )

    if selection_mode == "strike":
        data["Selection Score"] = (
            data["Strike Distance %"] * 10
            + data["Spread %"] * 5
            + data["Premium %"] * 5
        )

    elif selection_mode == "delta":
        data["Selection Score"] = (
            data["Delta Distance"] * 10
            + data["Spread %"] * 5
            + data["Premium %"] * 5
        )

    elif selection_mode == "balanced":
        data["Selection Score"] = (
            data["Strike Distance %"] * 10
            + data["Delta Distance"] * 2
            + data["Spread %"] * 5
            + data["Premium %"] * 5
        )

    else:
        raise ValueError(
            "selection_mode must be "
            "'strike', 'delta', or 'balanced'."
        )

    return data.sort_values(
        by="Selection Score"
    )