"""Download 5 years of daily prices for the whole universe to data/prices.csv. Run once: python fetch_data.py"""
import sys

import pandas as pd
import yfinance as yf

universe = pd.read_csv("data/asset_universe.csv")
prices = yf.download(universe["ticker"].tolist(), period="5y", auto_adjust=True, progress=False)["Close"]
missing = sorted(set(universe["ticker"]) - set(prices.dropna(axis=1, how="all").columns))
if missing:
    sys.exit(f"No prices for {', '.join(missing)}; data/prices.csv left unchanged. Try again later.")
prices.to_csv("data/prices.csv")
print(f"Saved {prices.shape[1]} tickers x {prices.shape[0]} days to data/prices.csv")
