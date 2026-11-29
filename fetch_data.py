"""Download 5 years of daily prices for the whole universe to data/prices.csv. Run once: python fetch_data.py"""
import pandas as pd
import yfinance as yf

universe = pd.read_csv("data/asset_universe.csv")
prices = yf.download(universe["ticker"].tolist(), period="5y", auto_adjust=True, progress=False)["Close"]
prices.to_csv("data/prices.csv")
print(f"Saved {prices.shape[1]} tickers x {prices.shape[0]} days to data/prices.csv")
