# AI Stock Analyst

A small agent built with [Google ADK](https://google.github.io/adk-docs/) that
analyses stocks (NSE by default) by calling real tools, then has Gemini
explain the results in plain language.

> Educational project. **Not investment advice.**

## What it does

Ask it something like:

> "Analyse INFY for the last year."

The agent (Gemini) decides which tools to call, calls them, and then
explains the output conversationally - with a disclaimer.

## Tools

| Tool | What it does |
|---|---|
| `get_price_history` | Fetches daily OHLCV price data via `yfinance` (defaults to NSE, e.g. `INFY` -> `INFY.NS`). |
| `compute_technical_indicators` | Computes RSI(14), MACD(12,26,9), and 50/200-day SMAs with `pandas-ta`, plus simple overbought/oversold and golden-cross/death-cross flags. |
| `backtest_sma_crossover` | Backtests a simple 50/200-day SMA crossover strategy (long when fast SMA > slow SMA, otherwise cash) vs. buy-and-hold, with no transaction costs modelled. |

The agent never does math itself - every number in its answer comes from
one of these tool calls, which Gemini then narrates.

## Project layout

```
ai-stock-analyst/
├── stock_analyst_agent/
│   ├── __init__.py      # exposes root_agent (for `adk web` / `adk run`)
│   ├── agent.py         # ADK Agent definition + instructions
│   └── tools.py         # the 3 tool functions (pure pandas/yfinance/pandas-ta)
├── tests/
│   └── test_tools.py    # smoke tests for the tools (no API key needed)
├── main.py              # simple CLI runner
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\Activate.ps1 for PowerShell
pip install -r requirements.txt
```

Get a free Gemini API key at <https://aistudio.google.com/apikey>, then:

```bash
cp .env.example .env
# edit .env and paste your key into GOOGLE_API_KEY
```

## Run it

**CLI (one-shot):**

```bash
python main.py "Analyse INFY for the last year."
```

**CLI (interactive):**

```bash
python main.py
```

**ADK's own dev UI** (chat UI + tool call inspector, run from the project root):

```bash
adk web
```
then open the printed localhost URL and pick `stock_analyst_agent` from the dropdown.

## Test the tools without an API key

The tools themselves (price fetch, indicators, backtest) don't need Gemini -
only the "explain it in plain language" step does. You can sanity-check them
directly:

```bash
python -m tests.test_tools
```

This hits `yfinance` for live NSE data and prints RSI/MACD/backtest output
for INFY.

## Example

```
> Analyse INFY for the last year.

INFY (INFY.NS) is trading around ₹1,220 as of 2026-12-07.

- RSI(14) is ~64, which is in neutral territory (not yet overbought, which
  usually starts above 70).
- MACD is above its signal line, which is typically read as a bullish
  short-term momentum signal.
- The 50-day average (~₹1,098) is below the 200-day average (~₹1,127),
  i.e. still in "death cross" territory from a trend-following point of
  view, even though recent momentum looks positive.

Disclaimer: This is an automated educational analysis, not investment
advice. Do your own research or consult a licensed financial advisor
before making investment decisions.
```

(The numbers above are real output from the tools - captured via `python -m
tests.test_tools` - hand-written into prose here since this environment has
no Gemini API key configured to run the LLM step live. Numbers will differ
every day; wire up a key and run `python main.py "..."` to see Gemini's own
phrasing.)

## Notes / limitations

- Indicators and the backtest are deliberately simple (RSI/MACD/SMA
  crossover) - this is a demo of the **agent + tool-calling pattern**,
  not a production trading system.
- The backtest ignores transaction costs, slippage, taxes, and dividends.
- Defaults to NSE (`.NS`) when no exchange suffix is given; pass a full
  Yahoo Finance ticker (e.g. `AAPL`, `RELIANCE.NS`, `TCS.NS`) for others.
- No investment advice is given or implied anywhere in this project.

## License

Apache License 2.0 - see [LICENSE](LICENSE).
