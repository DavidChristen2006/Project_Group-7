"""models/stock_metadata.py: hedge research implementation.

Functions are documented at their point of definition.
Historical outputs are research estimates, not executable orders.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Extent and the team's own contribution are described in
    detail in docs/DECLARATION_of_AI_Use.txt.
"""

from dataclasses import dataclass

@dataclass
class StockMetadata:
    """Represent StockMetadata within the hedge research workflow.
    """
    name: str
    country: str
    exchange: str
    economic_sector: str
    industry_group: str
    industry: str
    currency: str | None = None