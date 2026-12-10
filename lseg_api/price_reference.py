
"""Use a closing-price reference if the current price is unavailable.

The caller must have an open LSEG session.

TR.PriceClose is a research reference, not a live quote.
No prices are invented or estimated.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import pandas as pd


@dataclass(frozen=True)
class PriceReference:
    """Store an immutable reference price and its source metadata.

    Attributes:
        value (float): Numeric reference price.
        source (str): Source identifier, such as "existing_price_wrapper"
            or "TR.PriceClose".
        price_date (date or None): Closing-price observation date when
            confirmed. None for wrapper prices or unavailable dates.
        is_close_fallback (bool): Whether the price came from the
            closing-price fallback.

    Notes:
        Price validation is performed by get_reference_price(), not
        by the dataclass constructor.
    """
    value: float
    source: str
    price_date: date | None
    is_close_fallback: bool


def get_reference_price(ric: str) -> PriceReference:
    """Retrieve a positive, finite reference price for an instrument.

    First call the existing equity-price wrapper. Validate and return
    its result when it is not None. An invalid wrapper result raises
    an error rather than triggering the fallback.

    If the wrapper returns None, request TR.PriceClose. Filter responses
    to the requested instrument when an Instrument column is present,
    require exactly one numeric closing-price value, and validate it.

    Attempt a separate request for the closing-price observation date.
    If the date is unavailable or its retrieval fails, leave it as None.

    Args:
        ric (str): LSEG Reuters Instrument Code of the requested instrument.

    Returns:
        PriceReference: Positive, finite price with its source identifier,
            optional observation date, and closing-fallback flag.
    """

    import lseg.data as ld

    from lseg_api.equity import (
        get_current_equity_price,
    )

    raw = get_current_equity_price(ric)

    # First retain the existing working price retrieval method.
    if raw is not None:

        try:
            value = float(raw)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid LSEG price for {ric}: {raw!r}"
            ) from exc

        if not isfinite(value) or value <= 0:
            raise ValueError(
                f"Invalid LSEG price for {ric}: {value!r}"
            )

        return PriceReference(
            value=value,
            source="existing_price_wrapper",
            price_date=None,
            is_close_fallback=False,
        )

    # If the wrapper returns None, use an observed LSEG
    # closing price rather than ending the whole analysis.
    frame = ld.get_data(
        universe=[ric],
        fields=["TR.PriceClose"],
    )

    if frame is None or frame.empty:
        raise ValueError(
            f"No current price or TR.PriceClose "
            f"available for {ric}"
        )

    # Ensure the response matches the requested instrument.
    if "Instrument" in frame.columns:

        frame = frame.loc[
            frame["Instrument"]
            .astype(str)
            .str.strip()
            .str.upper()
            == ric.strip().upper()
        ]

        if frame.empty:
            raise ValueError(
                f"TR.PriceClose response did not match {ric}"
            )

    field = next(
        (
            column
            for column in frame.columns
            if str(column).strip().lower()
            in {
                "price close",
                "tr.priceclose",
            }
        ),
        None,
    )

    if field is None:
        raise ValueError(
            f"TR.PriceClose field missing for {ric}; "
            f"columns={list(frame.columns)}"
        )

    values = pd.to_numeric(
        frame[field],
        errors="coerce",
    ).dropna()

    if len(values) != 1:
        raise ValueError(
            f"Expected exactly one numeric "
            f"TR.PriceClose for {ric}"
        )

    value = float(values.iloc[0])

    if not isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid TR.PriceClose for {ric}: {value!r}"
        )

    # Retrieve the observation date if available.
    price_date = None

    try:
        date_frame = ld.get_data(
            universe=[ric],
            fields=["TR.PriceClose.date"],
        )

        if date_frame is not None and not date_frame.empty:

            if "Instrument" in date_frame.columns:

                date_frame = date_frame.loc[
                    date_frame["Instrument"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    == ric.strip().upper()
                ]

            if len(date_frame) == 1:

                date_column = next(
                    (
                        col
                        for col in date_frame.columns
                        if col != "Instrument"
                        and "date" in str(col).lower()
                    ),
                    None,
                )

                if date_column is not None:

                    parsed = pd.to_datetime(
                        date_frame.iloc[0][date_column],
                        errors="coerce",
                    )

                    if pd.notna(parsed):
                        price_date = parsed.date()

    except Exception:
        # The date is optional. If it cannot be confirmed,
        # report it as unknown, never as today's date.
        pass

    return PriceReference(
        value=value,
        source="TR.PriceClose",
        price_date=price_date,
        is_close_fallback=True,
    )
