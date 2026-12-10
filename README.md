# Equity Hedge Explorer

A Streamlit application for researching how to protect a stock position against price drops. It retrieves live stock, ETF and option data from LSEG, compares hedging strategies by their payoff, and adds machine-learning guidance trained on historical hedge outcomes.

Course project of Group 7 (University of St. Gallen, HSG): Alex Babka, David Christen, Rafael Chen, Giacomo Bergamini, Matus Jancok.

> **Research tool, not investment advice.** No orders are placed. Quotes can be delayed or stale, and options carry expiry and contract risks. Model output is a historical research result, not a forecast of future prices.

## What the app does

You enter a stock, the number of shares, how long you want protection, an optional ETF and what matters most to you. The app then shows:

- **Direct stock hedges:** protective put, collar and put spread, built from real option quotes. Payoff curves show profit and loss **at option expiry**, which can differ from your target date.
- **ETF hedge:** a short position in a related ETF, sized with the stock's beta to the ETF, compared with the direct options. A joint heatmap shows stock and ETF returns together.
- **Past risk and return:** how comparable hedges would have performed historically.
- **Model guidance (machine learning):** a recommended hedge based on models trained on historical option candidates (see below).

The consumer interface (`UI.py`) has three workspaces:

| Workspace | Content |
| --- | --- |
| **Your plan** | Position form and four tabs: *Stock protection*, *ETF comparison*, *Past risk & return*, *Model guidance* |
| **Advanced tools** | Contract details, quote audits, scenario and forecast views |
| **Research library** | Saved results of the historical ML experiments, read-only |

Form options: planning period of 1, 3, 6 or 12 months (or a custom number of trading sessions) and a preference of *More protection*, *Balanced* or *More upside*.

## Installation

1. Install **Python 3.11 or newer**.
2. Open a terminal in the project folder and install the dependencies:

   python -m pip install -r requirements.txt

3. **LSEG access (needed for live data).** Start LSEG Workspace and sign in with an account that has the required data entitlements. The app opens the default session with `ld.open_session()`. If your setup needs a configuration file, keep your own `lseg-data.config.json` out of version control (it is listed in `.gitignore`).
4. **Data files.** The project's data and trained models are stored in `data/` and are not part of the source code. Obtain them from the GitHub repository via **Git LFS** (`git lfs install`, then `git lfs pull`) or from the `data.zip` provided by the team, and keep the original folder structure (`data/processed/...`). Without them the live hedge tabs still work, but model guidance and the research library report what is missing instead of showing results. LSEG data are licensed and must not be redistributed.

## Run

python -m streamlit run hedging_app.py

On Windows, `py -m streamlit run hedging_app.py` also works. The app resolves all paths relative to the project folder, so it does not depend on the current working directory.

## Machine-learning guidance

- **Task:** supervised regression. For each historical hedge candidate, the models predict two outcomes compared with staying unhedged: the *hedge improvement* in return and the *drawdown improvement*.
- **Ranking:** the app combines both predictions into one utility score (return plus a weighted drawdown term). The weight depends on your preference: 1.5 for *More protection*, 0.5 for *Balanced*, 0.0 for *More upside*.
- **Models:** nine candidates, namely OLS, Ridge, Lasso, Elastic Net, principal component regression, partial least squares, Random Forest, gradient boosting and XGBoost, trained for six horizons (21, 42, 63, 84, 126 and 252 trading sessions).
- **Validation:** chronological 60/20/20 split into training, validation and test data, with the random seed fixed at 42. The model shown is chosen by its validation performance, and a conservative rule withholds a recommendation if the expected utility is not positive.
- **Training data:** historical LSEG option candidates (saved dataset `six_horizon_reconciled_v1`).
- **Availability:** guidance requires current option quotes. If only the previous closing price is available (for example outside market hours), direct options and model guidance are switched off and the app says so.

### Limitations

- The training set is small for a decision policy: the saved policy rests on a limited number of historical decisions from few stocks, so results are indicative and not independently validated holdouts.
- Contract multipliers, strike and expiry mismatches, quote staleness, basis risk, transaction costs and short-ETF financing are not fully modelled and need the user's judgement.
- Stock and ETF quotes may be in different currencies. The app performs **no currency conversion**, so combined results across currencies are not economically meaningful.

## Project structure

| Location | Purpose |
| --- | --- |
| `hedging_app.py` | Application entry point and calculation engine |
| `UI.py` | Consumer interface (Your plan, Advanced tools, Research library) |
| `dashboard_visuals.py` | Reusable Plotly charts |
| `project_paths.py` | Central, project-relative path helpers |
| `lseg_api/` | LSEG market-data access: instruments, quotes, options, ETF option discovery |
| `analytics/` | Option mathematics |
| `pipeline/` | Generation of historical hedge candidates |
| `ml/` | Dataset preparation, model training and walk-forward validation |
| `data_pipeline/` | Data collection, payoff engine, scenario analysis and saved-result views |
| `models/` | Stock metadata |
| `six_horizon_ml.py`, `train_nine_candidate_models.py`, `risk_aware_hedge.py`, `broad_equity_six_horizon.py` | Six-horizon training, model selection and inference |
| `tests/` | Automated tests |
| `docs/` | Documentation, including the declaration of AI use |

## Tests

python -m pytest -q


## Use of generative AI

Generative AI (ChatGPT and Claude) was used substantially in this project. Tools, scope of use per area and the team's own contribution are documented in [`docs/DECLARATION_of_AI_Use.pdf`](docs/DECLARATION_of_AI_Use.pdf). Each Python module refers to this document in its docstring.