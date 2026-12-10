"""Offline regression checks for the compact calculator and saved research UI.

AI use:
    Generative AI (ChatGPT, Claude) was used in developing this code and its documentation.
    Tools, Extent and the team's own contribution are described in
    detail in docs/DECLARATION_of_AI_Use.txt.
"""

from __future__ import annotations

import ast
from pathlib import Path

from project_paths import PROJECT_ROOT


def _code(path: str) -> str:
    """ Read a repository source file as UTF-8 text.

    Args:
        path (str): Source file path relative to PROJECT_ROOT.

    Returns:
        str: Complete contents of the requested file.
    """
    return (PROJECT_ROOT / path).read_text(encoding="utf-8")


def test_one_position_form_no_currency_gate():
    """Check the calculator's form calls and currency-related source markers.

    Parse hedging_app.py and locate its top-level main function.
    Require exactly one form_submit_button attribute call and a direct
    evaluate_cross_hedge call within that function.

    Verify that the file contains FX_DISCLAIMER and does not contain
    the same_currency string.

    Args:
        None.

    Returns:
        None.
    """
    tree = ast.parse(_code("hedging_app.py"))
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [
        node.func.attr for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert calls.count("form_submit_button") == 1
    assert "evaluate_cross_hedge" in [
        node.func.id for node in ast.walk(main)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "same_currency" not in _code("hedging_app.py")
    assert "FX_DISCLAIMER" in _code("hedging_app.py")


def test_historical_overview_does_not_call_lseg_or_training():
    """Check historical-overview source for saved-research dependencies.

    Require a nonempty module docstring and the read_forecasts and
    rank_validation_models strings. Verify that open_session and
    train( do not appear in the source.

    Args:
        None.

    Returns:
        None.
"""
    text = _code("data_pipeline/historical_research_overview.py")
    tree = ast.parse(text)
    assert ast.get_docstring(tree)
    assert "read_forecasts" in text
    assert "rank_validation_models" in text
    assert "open_session" not in text
    assert "train(" not in text


def test_bootstrap_runs_without_a_run_button():
    """Check bootstrap source for the saved-result lookup and removed button label.

    Verify that the previous "Run paired moving-block bootstrap" label
    is absent and that the expected joint_bootstrap_result lookup from
    Streamlit session state is present.

    Args:
        None.

    Returns:
        None.
    """
    text = _code("data_pipeline/block_bootstrap.py")
    assert '"Run paired moving-block bootstrap"' not in text
    assert 'saved_outcome = st.session_state.get("joint_bootstrap_result")' in text


def test_cli_does_not_require_same_currency():
    """Check CLI source for removal of the previous currency-consent condition.

    Verify that the exact "if not args.assume_same_currency:" condition
    is absent and that the "FX conversion is omitted" notice is present.

    Args:
        None.

    Returns:
        None.
    """
    text = _code("data_pipeline/estimate_etf_beta.py")
    assert "if not args.assume_same_currency:" not in text
    assert "FX conversion is omitted" in text
