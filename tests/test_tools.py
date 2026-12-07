"""
Lightweight smoke tests for the tool functions, independent of the
ADK agent / Gemini (no API key needed - these just hit yfinance).

Run with:
    python -m tests.test_tools
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stock_analyst_agent.tools import (  # noqa: E402
    backtest_sma_crossover,
    compute_technical_indicators,
    get_price_history,
)

SYMBOL = "INFY"


def test_get_price_history():
    result = get_price_history(SYMBOL, period="6mo")
    assert "error" not in result, result
    assert result["symbol"] == "INFY.NS"
    assert result["rows"] > 0
    print("get_price_history OK:", result["last_close"])


def test_compute_technical_indicators():
    result = compute_technical_indicators(SYMBOL, period="1y")
    assert "error" not in result, result
    assert result["rsi_14"] is not None
    assert result["macd"] is not None
    print(
        "compute_technical_indicators OK: RSI",
        result["rsi_14"],
        "| MACD trend:",
        result["macd_trend"],
    )


def test_backtest_sma_crossover():
    result = backtest_sma_crossover(SYMBOL, period="2y")
    assert "error" not in result, result
    assert "strategy_total_return_pct" in result
    print(
        "backtest_sma_crossover OK: strategy",
        result["strategy_total_return_pct"],
        "% vs buy&hold",
        result["buy_and_hold_total_return_pct"],
        "%",
    )


def test_unknown_symbol_returns_error():
    result = get_price_history("THISISNOTAREALTICKERXYZ", period="1mo")
    assert "error" in result
    print("unknown symbol correctly returns error")


if __name__ == "__main__":
    test_get_price_history()
    test_compute_technical_indicators()
    test_backtest_sma_crossover()
    test_unknown_symbol_returns_error()
    print("\nAll tool smoke tests passed.")
