"""
Tool functions for the AI Stock Analyst agent.

Each function here is a plain Python function with type hints and a
docstring. The ADK agent wraps these directly as callable "tools" -
the LLM decides when to call them and with what arguments, based on
the docstring and signature.

All functions return plain dicts (JSON-serialisable) so they are easy
for the LLM to read back and reason about.
"""

from __future__ import annotations

import pandas as pd
import pandas_ta as ta
import yfinance as yf


def _normalize_symbol(symbol: str) -> str:
    """Default to NSE (.NS) if no exchange suffix is given."""
    symbol = symbol.strip().upper()
    if "." not in symbol:
        symbol = f"{symbol}.NS"
    return symbol


def get_price_history(symbol: str, period: str = "1y") -> dict:
    """Fetch historical daily OHLCV price data for a stock.

    Args:
        symbol: Ticker symbol, e.g. "INFY" or "RELIANCE.NS". If no
            exchange suffix is given, ".NS" (NSE) is assumed.
        period: How far back to fetch. One of "1mo", "3mo", "6mo",
            "1y", "2y", "5y", "max". Defaults to "1y".

    Returns:
        A dict with the symbol, number of rows fetched, the date
        range, and the last 5 rows of OHLCV data as a preview.
    """
    ticker = _normalize_symbol(symbol)
    df = yf.Ticker(ticker).history(period=period)

    if df is None or df.empty:
        return {
            "symbol": ticker,
            "error": f"No price data found for '{ticker}'. Check the symbol.",
        }

    df.index = df.index.strftime("%Y-%m-%d")
    preview = df[["Open", "High", "Low", "Close", "Volume"]].tail(5).round(2)

    return {
        "symbol": ticker,
        "rows": len(df),
        "start_date": df.index[0],
        "end_date": df.index[-1],
        "last_close": round(float(df["Close"].iloc[-1]), 2),
        "recent_rows": preview.to_dict(orient="index"),
    }


def _fetch_ohlc(symbol: str, period: str) -> pd.DataFrame:
    ticker = _normalize_symbol(symbol)
    df = yf.Ticker(ticker).history(period=period)
    if df is None or df.empty:
        raise ValueError(f"No price data found for '{ticker}'.")
    return df


def compute_technical_indicators(symbol: str, period: str = "1y") -> dict:
    """Compute RSI(14), MACD(12,26,9) and 50/200-day SMAs for a stock.

    Args:
        symbol: Ticker symbol, e.g. "INFY" or "RELIANCE.NS". If no
            exchange suffix is given, ".NS" (NSE) is assumed.
        period: History window to compute indicators over. Needs to be
            at least "1y" for the 200-day SMA to be meaningful.

    Returns:
        A dict with the symbol, the latest value of each indicator,
        and simple derived flags (e.g. whether RSI is overbought,
        whether the 50-day SMA is above the 200-day SMA).
    """
    ticker = _normalize_symbol(symbol)
    try:
        df = _fetch_ohlc(ticker, period)
    except ValueError as exc:
        return {"symbol": ticker, "error": str(exc)}

    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.sma(length=50, append=True)
    df.ta.sma(length=200, append=True)

    latest = df.iloc[-1]

    def _safe_round(value, ndigits=2):
        return None if pd.isna(value) else round(float(value), ndigits)

    rsi = _safe_round(latest.get("RSI_14"))
    macd = _safe_round(latest.get("MACD_12_26_9"))
    macd_signal = _safe_round(latest.get("MACDs_12_26_9"))
    macd_hist = _safe_round(latest.get("MACDh_12_26_9"))
    sma50 = _safe_round(latest.get("SMA_50"))
    sma200 = _safe_round(latest.get("SMA_200"))

    rsi_zone = None
    if rsi is not None:
        rsi_zone = "overbought" if rsi >= 70 else "oversold" if rsi <= 30 else "neutral"

    macd_trend = None
    if macd is not None and macd_signal is not None:
        macd_trend = "bullish (MACD above signal)" if macd > macd_signal else "bearish (MACD below signal)"

    sma_trend = None
    if sma50 is not None and sma200 is not None:
        sma_trend = "golden cross zone (50 > 200)" if sma50 > sma200 else "death cross zone (50 < 200)"

    return {
        "symbol": ticker,
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "last_close": _safe_round(latest["Close"]),
        "rsi_14": rsi,
        "rsi_zone": rsi_zone,
        "macd": macd,
        "macd_signal": macd_signal,
        "macd_histogram": macd_hist,
        "macd_trend": macd_trend,
        "sma_50": sma50,
        "sma_200": sma200,
        "sma_trend": sma_trend,
    }


def backtest_sma_crossover(
    symbol: str,
    period: str = "2y",
    fast_window: int = 50,
    slow_window: int = 200,
    initial_capital: float = 100000.0,
) -> dict:
    """Backtest a simple moving-average crossover strategy.

    Strategy: go long when the fast SMA crosses above the slow SMA,
    exit to cash when it crosses back below. This is a well-known,
    simple strategy used here for illustration, not a recommendation.

    Args:
        symbol: Ticker symbol, e.g. "INFY" or "RELIANCE.NS".
        period: History window to backtest over (longer is better for
            a 50/200 crossover, e.g. "2y" or "5y").
        fast_window: Fast SMA length (default 50).
        slow_window: Slow SMA length (default 200).
        initial_capital: Hypothetical starting capital in rupees.

    Returns:
        A dict summarising number of trades, strategy return vs.
        buy-and-hold return, and the final portfolio value.
    """
    ticker = _normalize_symbol(symbol)
    try:
        df = _fetch_ohlc(ticker, period)
    except ValueError as exc:
        return {"symbol": ticker, "error": str(exc)}

    if len(df) < slow_window + 5:
        return {
            "symbol": ticker,
            "error": (
                f"Not enough history ({len(df)} rows) for a {slow_window}-day "
                f"SMA. Try a longer 'period' (e.g. '5y')."
            ),
        }

    df[f"sma_fast"] = ta.sma(df["Close"], length=fast_window)
    df[f"sma_slow"] = ta.sma(df["Close"], length=slow_window)
    df = df.dropna(subset=["sma_fast", "sma_slow"]).copy()

    # position[t] = 1 if fast SMA is above slow SMA on day t, else 0.
    df["position"] = (df["sma_fast"] > df["sma_slow"]).astype(int)
    # Trade on the next day's return using today's signal (avoid lookahead).
    df["daily_return"] = df["Close"].pct_change()
    df["strategy_return"] = df["position"].shift(1).fillna(0) * df["daily_return"]

    # Count crossover events (signal changes).
    crossovers = df["position"].diff().fillna(0)
    num_trades = int((crossovers != 0).sum())

    strategy_growth = (1 + df["strategy_return"].fillna(0)).cumprod()
    buy_hold_growth = (1 + df["daily_return"].fillna(0)).cumprod()

    strategy_total_return = float(strategy_growth.iloc[-1] - 1)
    buy_hold_total_return = float(buy_hold_growth.iloc[-1] - 1)

    final_value_strategy = round(initial_capital * strategy_growth.iloc[-1], 2)
    final_value_buy_hold = round(initial_capital * buy_hold_growth.iloc[-1], 2)

    return {
        "symbol": ticker,
        "period": period,
        "fast_window": fast_window,
        "slow_window": slow_window,
        "start_date": df.index[0].strftime("%Y-%m-%d"),
        "end_date": df.index[-1].strftime("%Y-%m-%d"),
        "num_crossover_trades": num_trades,
        "current_position": "long" if df["position"].iloc[-1] == 1 else "cash",
        "strategy_total_return_pct": round(strategy_total_return * 100, 2),
        "buy_and_hold_total_return_pct": round(buy_hold_total_return * 100, 2),
        "initial_capital": initial_capital,
        "final_value_strategy": final_value_strategy,
        "final_value_buy_and_hold": final_value_buy_hold,
        "note": (
            "Simple long/cash crossover backtest, no transaction costs, "
            "slippage or taxes modelled. Educational illustration only."
        ),
    }
