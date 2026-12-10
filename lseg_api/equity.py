"""Retrieve stock prices, history and reference data from LSEG.

Provides the current price, daily history with return and risk columns,
dividend yield, stock metadata and quote currency of a stock.
Historical outputs are research estimates, not executable orders.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

import lseg.data as ld
import pandas as pd

from models.stock_metadata import StockMetadata
from lseg_api.pricing import get_delayed_streaming_snapshot


def get_current_equity_price(ric):
    """Get the latest traded price of a stock from a delayed snapshot.

    Args:
        ric (str): RIC of the stock.

    Returns:
        float | None: Last traded price, or None if it is unavailable or the
            request fails (the error is printed).
    """
    try:
        data = get_delayed_streaming_snapshot(
            universe=[ric],
            fields=["TRDPRC_1"]
        )

        if data.empty:
            return None

        price = data["TRDPRC_1"].iloc[0]

        if pd.isna(price):
            return None

        return float(price)

    except Exception as error:
        print(
            f"Current price unavailable for {ric}: {error}"
        )

        return None
    
def get_equity_history(
        ric: str,
        start_date: str,
        end_date: str,
        interval: str = "1d"
) -> pd.DataFrame:
    """Get the price history of a stock with return and risk columns.

    Renames the LSEG fields to ``Open``, ``High``, ``Low``, ``Close`` and
    ``Volume`` and adds ``Return``, ``Running_Max``, ``Drawdown``,
    ``Volatility_20D`` and ``Volatility_20D_Annualized`` (252 trading days).

    Args:
        ric (str): RIC of the stock.
        start_date (str): First date of the history.
        end_date (str): Last date of the history.
        interval (str): Data interval, e.g. "1d".

    Returns:
        pd.DataFrame: History with the price, volume and risk columns.
    """
    data = ld.get_history(
        universe=ric,
        fields=[
            "OPEN_PRC",
            "HIGH_1",
            "LOW_1",
            "TRDPRC_1",
            "ACVOL_UNS"],
        start=start_date,
        end=end_date,
        interval=interval)
    data = data.rename(columns={
    "OPEN_PRC": "Open",
    "HIGH_1": "High",
    "LOW_1": "Low",
    "TRDPRC_1": "Close",
    "ACVOL_UNS": "Volume"})
    data["Return"] = data["Close"].pct_change()
    data["Running_Max"] = data["Close"].cummax()
    data["Drawdown"] = data["Close"] / data["Running_Max"] - 1
    data["Volatility_20D"] = data["Return"].rolling(20).std()
    data["Volatility_20D_Annualized"] = (
    data["Volatility_20D"] * (252 ** 0.5))
    return data

def get_dividend_yield(
    ric,
    lookback_years=2
):
    """Get the dividend yield of a stock as a decimal.

    Uses the current LSEG value. If it is unavailable, the latest value
    within ``lookback_years`` is used, and 0.0 if there is none.

    Args:
        ric (str): RIC of the stock.
        lookback_years (int): Years of history searched as a fallback.

    Returns:
        float: Dividend yield as a fraction (0.02 means 2 %).
    """
    try:
        data = ld.get_data(
            universe=[ric],
            fields=[
                "TR.DividendYield"
            ]
        )

        if not data.empty:
            value = data.iloc[0, 1]

            if not pd.isna(value):
                return float(value) / 100

    except Exception as error:
        print(
            f"Current dividend yield unavailable "
            f"for {ric}: {error}"
        )

    end_date = (
        pd.Timestamp.today()
        .normalize()
    )

    start_date = (
        end_date
        - pd.DateOffset(
            years=lookback_years
        )
    )

    try:
        historical_data = ld.get_data(
            universe=[ric],
            fields=[
                "TR.DividendYield.date",
                "TR.DividendYield"
            ],
            parameters={
                "SDate":
                    start_date.strftime(
                        "%Y-%m-%d"
                    ),
                "EDate":
                    end_date.strftime(
                        "%Y-%m-%d"
                    ),
                "Frq": "D"
            }
        )

        if not historical_data.empty:

            yield_column = (
                historical_data.columns[-1]
            )

            valid_yields = (
                historical_data[
                    yield_column
                ]
                .dropna()
            )

            if not valid_yields.empty:
                return float(
                    valid_yields.iloc[-1]
                ) / 100

    except Exception as error:
        print(
            f"Historical dividend yield "
            f"unavailable for {ric}: "
            f"{error}"
        )

    print(
        f"No dividend yield available "
        f"for {ric}. Using 0.0."
    )

    return 0.0

def get_stock_metadata(ric):
    """Get the name, country, exchange and sector data of a stock.

    Args:
        ric (str): RIC of the stock.

    Returns:
        StockMetadata: Name, country, exchange and TRBC sector, industry
            group and industry. The currency is left empty.

    Raises:
        ValueError: If LSEG returns no data for the RIC.
    """
    data = ld.get_data(
        universe=[ric],
        fields=[
            "TR.CommonName",
            "TR.HeadquartersCountry",
            "TR.ExchangeName",
            "TR.TRBCEconomicSector",
            "TR.TRBCIndustryGroup",
            "TR.TRBCIndustry"
        ],
        header_type=ld.HeaderType.NAME
    )

    if data.empty:
        raise ValueError(
            f"No stock metadata available for {ric}."
        )

    return StockMetadata(
        name=data["TR.CommonName"].iloc[0],
        country=data["TR.HeadquartersCountry"].iloc[0],
        exchange=data["TR.ExchangeName"].iloc[0],
        economic_sector=data["TR.TRBCEconomicSector"].iloc[0],
        industry_group=data["TR.TRBCIndustryGroup"].iloc[0],
        industry=data["TR.TRBCIndustry"].iloc[0],
        currency=None
    )

def get_quote_currency(ric):
    """Get the currency in which a stock is quoted.

    Args:
        ric (str): RIC of the stock.

    Returns:
        str: Currency code of the closing price.

    Raises:
        ValueError: If no currency data is returned or the currency is
            missing.
    """
    data = ld.get_data(
        universe=[ric],
        fields=[
            "TR.PriceClose.currency"
        ],
        header_type=ld.HeaderType.NAME
    )

    if data.empty or data.shape[1] < 2:
        raise ValueError(
            f"No currency data available for {ric}."
        )

    currency = data.iloc[0, 1]

    if pd.isna(currency):
        raise ValueError(
            f"Currency is missing for {ric}."
        )

    return str(currency)