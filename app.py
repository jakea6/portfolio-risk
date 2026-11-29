import os
from pathlib import Path

import anthropic
import openai
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

import profiler
from src.metric_calculations import compute_metrics

BENCHMARK = "SPY"

st.set_page_config(page_title="Portfolio Risk Analyser", layout="wide")

SAMPLE_DIR = Path("data/sample_client")
OPENING = "Hello, I'm ready to start."


@st.cache_data
def load_universe():
    return pd.read_csv("data/asset_universe.csv")


@st.cache_data(ttl=3600)
def load_prices(tickers, period="5y"):
    data = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data.dropna(how="all")


def call_llm(fn, *args):
    """Run a profiler call with the sidebar's LLM settings, showing errors instead of crashing the demo."""
    ss = st.session_state
    provider = ss.get("llm_provider", next(iter(profiler.PROVIDERS)))
    cfg = profiler.LLMConfig(
        provider=provider,
        model=(ss.get(f"llm_model_{provider}") or "").strip(),
        api_key=(ss.get("llm_api_key") or "").strip(),
        base_url=(ss.get("llm_base_url") or "").strip() or profiler.PROVIDERS[provider]["base_url"],
    )
    if not cfg.api_key:
        st.error("Add your API key in the sidebar first.")
        return None
    if not cfg.model:
        st.error("Enter a model name in the sidebar.")
        return None
    try:
        return fn(cfg, *args)
    except (anthropic.AuthenticationError, openai.AuthenticationError):
        st.error(f"{provider} rejected that API key. Check it in the sidebar.")
    except (anthropic.RateLimitError, openai.RateLimitError):
        st.error("Rate limited (or out of credit). Wait a few seconds and try again.")
    except (anthropic.NotFoundError, openai.NotFoundError):
        st.error(f"Model '{cfg.model}' wasn't found on {provider}. Check the model name.")
    except (anthropic.APIStatusError, openai.APIStatusError) as e:
        st.error(f"API error ({e.status_code}): {e.message}")
    except (anthropic.APIConnectionError, openai.APIConnectionError):
        st.error("Couldn't reach the API. Check your internet connection and base URL.")
    except ValueError:
        st.error("The model didn't return a usable profile. Try again or use a stronger model.")
    return None


def load_sample_client():
    parts = [f"=== {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in sorted(SAMPLE_DIR.glob("*"))]
    st.session_state.notes = "\n\n".join(parts)
    if not st.session_state.get("client_name"):
        st.session_state.client_name = "Alex Morgan (sample)"


def load_saved_client():
    record = profiler.load_profile(st.session_state.get("saved_client"))
    if record:
        st.session_state.client_name = record["client_name"]
        st.session_state.profile = record["profile"]
        st.session_state.profile_msgs = record["transcript"]


universe = load_universe()
labels = universe["ticker"] + " – " + universe["name"]
label_to_ticker = dict(zip(labels, universe["ticker"]))

for k, v in {"holdings": {}, "profile_msgs": [], "profile": None, "docs_text": ""}.items():
    st.session_state.setdefault(k, v)

st.title("Test 2")

# ---- Sidebar ----
with st.sidebar:
    st.header("AI model")
    provider = st.selectbox("Provider", list(profiler.PROVIDERS), key="llm_provider")
    st.text_input("Model", value=profiler.PROVIDERS[provider]["default_model"], key=f"llm_model_{provider}")
    st.text_input("API key", type="password", key="llm_api_key")
    if provider.startswith("Other"):
        st.text_input("Base URL", placeholder="e.g. http://localhost:11434/v1", key="llm_base_url")

    st.header("1. Build your portfolio")
    choice = st.selectbox("Search assets", labels, index=None, placeholder="Type a ticker or name…")
    qty = st.number_input("Quantity (shares)", min_value=0.0, value=10.0, step=1.0)
    if st.button("Add to portfolio", width="stretch", disabled=choice is None):
        t = label_to_ticker[choice]
        st.session_state.holdings[t] = st.session_state.holdings.get(t, 0) + qty

    st.header("2. About you")
    profile = st.session_state.profile
    if profile:
        st.success(f"{st.session_state.get('client_name') or 'Client'}: "
                   f"**{profile['risk_label']}** ({profile['risk_score']}/7)")
        st.caption(f"Max drawdown tolerance: {profile['max_drawdown_pct']:.0f}% · "
                   f"Horizon: {profile['horizon_years']}y · Liquidity need: {profile['liquidity_need']}")
        risk_tolerance, horizon = profile["risk_label"], profile["horizon_years"]
    else:
        st.caption("Run the client profiler, or set manually:")
        risk_tolerance = st.select_slider("Risk tolerance", ["Low", "Medium", "High"], value="Medium")
        horizon = st.slider("Investment horizon (years)", 1, 30, 10)

tab_profiler, tab_portfolio = st.tabs(["1. Client profiler", "2. Portfolio risk"])

# ---- Tab 1: Client profiler ----
with tab_profiler:
    name_col, saved_col, load_col = st.columns([3, 3, 1], vertical_alignment="bottom")
    name_col.text_input("Client name", key="client_name", placeholder="e.g. Alex Morgan")
    saved = list(profiler.list_profiles())
    saved_col.selectbox("Saved clients", saved, index=None, key="saved_client",
                        placeholder="No saved clients yet" if not saved else "Choose a client…")
    load_col.button("Load", on_click=load_saved_client, disabled=not saved, width="stretch")

    with st.expander("Client documents", expanded=not st.session_state.profile_msgs):
        uploads = st.file_uploader("Meeting minutes, notes, investment history",
                                   type=["txt", "md", "csv", "pdf"], accept_multiple_files=True)
        st.button("Load sample client", on_click=load_sample_client)
        st.text_area("Or paste notes", key="notes", height=150)

    if st.button("Start profiling", type="primary"):
        docs = [f"=== {u.name} ===\n{profiler.extract_text(u.name, u.getvalue())}" for u in uploads or []]
        if st.session_state.get("notes"):
            docs.append(st.session_state.notes)
        st.session_state.docs_text = "\n\n".join(docs)
        st.session_state.profile = None
        msgs = [{"role": "user", "content": OPENING}]
        with st.spinner("Reading the client's documents…"):
            reply = call_llm(profiler.chat, msgs, st.session_state.docs_text)
        if reply:
            st.session_state.profile_msgs = msgs + [{"role": "assistant", "content": reply}]
            st.rerun()

    msgs = st.session_state.profile_msgs
    for m in msgs[1:]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"].replace(profiler.READY_MARKER, "").strip())

    finished = bool(msgs) and profiler.READY_MARKER in msgs[-1]["content"]
    if msgs and not finished:
        answer = st.chat_input("Your answer…")
        if answer:
            new_msgs = msgs + [{"role": "user", "content": answer}]
            with st.spinner("Thinking…"):
                reply = call_llm(profiler.chat, new_msgs, st.session_state.docs_text)
            if reply:
                st.session_state.profile_msgs = new_msgs + [{"role": "assistant", "content": reply}]
                st.rerun()

    if finished and st.session_state.profile is None:
        with st.spinner("Building the risk profile…"):
            result = call_llm(profiler.extract_profile, msgs, st.session_state.docs_text)
        if result:
            st.session_state.profile = result
            name = st.session_state.get("client_name") or "Unnamed client"
            profiler.save_profile(name, result, msgs)
            st.toast(f"Saved profile for {name}")
            st.rerun()

    p = st.session_state.profile
    if p:
        st.subheader("Risk profile")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Risk score", f"{p['risk_score']}/7", p["risk_label"], delta_color="off")
        m2.metric("Max drawdown tolerance", f"{p['max_drawdown_pct']:.0f}%")
        m3.metric("Horizon", f"{p['horizon_years']} years")
        m4.metric("Liquidity need", p["liquidity_need"].title())
        m5, m6, m7, _ = st.columns(4)
        max_loss, max_pos = p.get("max_loss_amount"), p.get("max_single_position_pct")
        m5.metric("Max loss (money)", f"{max_loss:,.0f}" if max_loss else "—")
        m6.metric("Max in one holding", f"{max_pos:.0f}%" if max_pos else "—")
        m7.metric("Loss-averse", "Yes" if p.get("loss_averse") else "No")
        st.info(p["capacity_vs_willingness"])
        left, right = st.columns(2)
        left.markdown("**Evidence**\n" + "\n".join(f"- {r}" for r in p["rationale"]))
        if p["red_flags"]:
            right.markdown("**Red flags**\n" + "\n".join(f"- {r}" for r in p["red_flags"]))

# ---- Tab 2: Portfolio risk ----
with tab_portfolio:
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

    profile = st.session_state.profile
    if profile:
        tolerance = profile["max_drawdown_pct"] / 100
        if abs(dd["max_drawdown"]) > tolerance:
            st.error(f"Historical max drawdown {abs(dd['max_drawdown']):.0%} exceeds the client's tolerance of "
                     f"{tolerance:.0%} ({profile['risk_label']}).")
        else:
            st.success(f"Historical max drawdown {abs(dd['max_drawdown']):.0%} is within the client's tolerance of "
                       f"{tolerance:.0%} ({profile['risk_label']}).")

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
