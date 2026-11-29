import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Portfolio Risk Analyser", layout="wide")


@st.cache_data
def load_universe():
    return pd.read_csv("data/asset_universe.csv")


@st.cache_data(ttl=3600)
def load_prices(tickers, period="5y"):
    data = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data.dropna(how="all")


universe = load_universe()
labels = universe["ticker"] + " – " + universe["name"]
label_to_ticker = dict(zip(labels, universe["ticker"]))

if "holdings" not in st.session_state:
    st.session_state.holdings = {}

st.title("Portfolio Risk Analyser")

# ---- Sidebar: build the portfolio ----
with st.sidebar:
    st.header("1. Build your portfolio")
    choice = st.selectbox("Search assets", labels, index=None, placeholder="Type a ticker or name…")
    qty = st.number_input("Quantity (shares)", min_value=0.0, value=10.0, step=1.0)
    if st.button("Add to portfolio", width="stretch", disabled=choice is None):
        t = label_to_ticker[choice]
        st.session_state.holdings[t] = st.session_state.holdings.get(t, 0) + qty

    st.header("2. About you")
    risk_tolerance = st.select_slider("Risk tolerance", ["Low", "Medium", "High"], value="Medium")
    horizon = st.slider("Investment horizon (years)", 1, 30, 10)

# ---- Main: holdings table ----
st.subheader("Your holdings")
if not st.session_state.holdings:
    st.info("Add assets from the sidebar to get started.")
    st.stop()

holdings_df = pd.DataFrame(
    {"ticker": list(st.session_state.holdings), "quantity": list(st.session_state.holdings.values())}
).merge(universe, on="ticker")

edited = st.data_editor(
    holdings_df[["ticker", "name", "asset_class", "quantity"]],
    disabled=["ticker", "name", "asset_class"],
    width="stretch",
)

b1, b2 = st.columns([1, 6])
if b1.button("Analyse portfolio", type="primary"):
    st.session_state.analysed = True
if b2.button("Clear portfolio"):
    st.session_state.holdings = {}
    st.session_state.analysed = False
    st.rerun()
if not st.session_state.get("analysed") or not (edited["quantity"] > 0).any():
    st.stop()

# ---- Analysis ----
tickers = tuple(sorted(edited.loc[edited["quantity"] > 0, "ticker"]))
with st.spinner("Fetching prices…"):
    prices = load_prices(tickers)

latest = prices.iloc[-1]
edited = edited[edited["quantity"] > 0].copy()
edited["price"] = edited["ticker"].map(latest)
edited["value"] = edited["quantity"] * edited["price"]
edited["weight"] = edited["value"] / edited["value"].sum()
weights = edited.set_index("ticker")["weight"]

returns = prices[weights.index].pct_change().dropna()
port_ret = returns @ weights
ann_vol = port_ret.std() * 252**0.5
ann_ret = port_ret.mean() * 252
var_95 = -port_ret.quantile(0.05)
cum = (1 + port_ret).cumprod()
max_dd = (cum / cum.cummax() - 1).min()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Portfolio value", f"${edited['value'].sum():,.0f}")
c2.metric("Annual return", f"{ann_ret:.1%}")
c3.metric("Annual volatility", f"{ann_vol:.1%}")
c4.metric("1-day VaR (95%)", f"{var_95:.2%}")
c5.metric("Max drawdown", f"{max_dd:.1%}")

left, right = st.columns(2)
left.plotly_chart(px.pie(edited, names="ticker", values="value", title="Allocation by asset"), width="stretch")
right.plotly_chart(
    px.pie(edited, names="asset_class", values="value", title="Allocation by asset class"), width="stretch"
)
st.plotly_chart(px.line(cum, title="Growth of $1 (historical)", labels={"value": "Value", "index": "Date"}),
                width="stretch")

st.subheader("AI feedback")
st.info(f"Agent summary goes here (risk tolerance: {risk_tolerance}, horizon: {horizon}y).")
