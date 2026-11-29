import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

from src.metric_calculations import compute_metrics

BENCHMARK = "SPY"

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
tickers = tuple(sorted(set(edited.loc[edited["quantity"] > 0, "ticker"]) | {BENCHMARK}))
with st.spinner("Fetching prices…"):
    prices = load_prices(tickers)

latest = prices.iloc[-1]
edited = edited[edited["quantity"] > 0].copy()
edited["price"] = edited["ticker"].map(latest)
edited["value"] = edited["quantity"] * edited["price"]
weights = edited.set_index("ticker")["value"] / edited["value"].sum()
portfolio_value = edited["value"].sum()

metrics = compute_metrics(
    prices=prices,
    weights=weights,
    asset_classes=universe.set_index("ticker")["asset_class"],
    benchmark_prices=prices[BENCHMARK],
    portfolio_value=portfolio_value,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Portfolio value", f"${portfolio_value:,.0f}")
c2.metric("Risk score (SRRI)", f"{metrics['srri']['score']} / 7",
          help=f"Annualised weekly volatility: {metrics['srri']['annualised_volatility']:.1%}")
c3.metric("Downside volatility", f"{metrics['downside_volatility']:.1%}")
c4.metric("Sharpe ratio", f"{metrics['sharpe_ratio']:.2f}", help=f"Risk-free rate {metrics['risk_free_rate']:.0%}")

c5, c6, c7, c8 = st.columns(4)
var = metrics["value_at_risk"]
c5.metric("1-day VaR (95%)", f"${var['var_1d_amount']:,.0f}",
          help=f"On 1 day in 20 you'd expect to lose at least {var['var_1d']:.2%}. "
               f"Average loss on those days: {var['cvar_1d']:.2%}")
dd = metrics["drawdown"]
c6.metric("Max drawdown", f"{dd['max_drawdown']:.1%}", help=f"{dd['peak_date']} → {dd['trough_date']}")
c7.metric(f"Beta vs {BENCHMARK}", f"{metrics['beta']:.2f}")
c8.metric("Effective holdings", f"{metrics['effective_holdings']:.1f} of {metrics['num_holdings']}")

left, right = st.columns(2)
rc = pd.DataFrame(metrics["risk_contribution"]).T.rename_axis("ticker").reset_index()
rc_long = rc.melt(id_vars="ticker", value_vars=["weight", "risk_contribution"], var_name="measure")
left.plotly_chart(
    px.bar(rc_long, x="ticker", y="value", color="measure", barmode="group",
           title="Share of value vs share of risk"),
    width="stretch",
)
exposure = pd.Series(metrics["exposure_by_class"], name="weight").rename_axis("asset_class").reset_index()
right.plotly_chart(px.pie(exposure, names="asset_class", values="weight", title="Exposure by asset class"),
                   width="stretch")

with st.expander("Raw metrics (sent to the AI agent)"):
    st.json(metrics)

st.subheader("AI feedback")
st.info(f"Agent summary goes here (risk tolerance: {risk_tolerance}, horizon: {horizon}y).")
