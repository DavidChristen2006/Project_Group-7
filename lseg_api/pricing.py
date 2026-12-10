"""Retrieve delayed LSEG price snapshots.

Provides one helper that requests delayed quotes for a list of RICs
through the LSEG pricing stream. Historical outputs are research
estimates, not executable orders.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Scope and the team's own contribution are described in
    detail in DECLARATION_of_AI_Use.pdf.
"""

import lseg.data as ld
import pandas as pd


def get_delayed_streaming_snapshot(
    universe,
    fields
):
    """Get a one-time snapshot of delayed quotes for one or more RICs.

    Adds the "/" prefix that requests delayed data, opens the pricing
    stream without updates, reads one snapshot and closes the stream. An
    open LSEG session is required.

    Args:
        universe (str | list[str]): One RIC or a list of RICs.
        fields (list[str]): Quote fields to request, e.g. ["BID", "ASK"].

    Returns:
        pd.DataFrame: Snapshot with one row per instrument, or an empty
            table if no data are returned.
    """
    if isinstance(universe, str):
        universe = [universe]

    delayed_universe = [
        ric if ric.startswith("/") else f"/{ric}"
        for ric in universe
    ]

    stream = ld.content.pricing.Definition(
        universe=delayed_universe,
        fields=fields
    ).get_stream()

    try:
        stream.open(
            with_updates=False
        )

        data = stream.get_snapshot()

    finally:
        stream.close()

    if data is None:
        return pd.DataFrame()

    return data.copy()