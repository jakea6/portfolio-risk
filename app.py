import os
from pathlib import Path

import anthropic
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

import profiler
from src.first_steps import DONE, NEXT, TAX_YEAR, build_checklist
from src.fx import currency_risk, fx_symbol, needs_fx, to_gbp
from src.metric_calculations import compute_metrics

BENCHMARK = "SPY"

st.set_page_config(page_title="Your money, first steps", page_icon="🌱", layout="wide")
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#6C63FF", "#FF8A65", "#26C6DA", "#FFCA28", "#66BB6A", "#EC6FCF",
                                       "#42A5F5", "#AB8DFF"]

st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #6C63FF 0%, #4FACFE 55%, #43E0A0 100%); color: white;
       padding: 1.8rem 2.2rem; border-radius: 28px; margin-bottom: 1.2rem;
       box-shadow: 0 10px 30px rgba(108, 99, 255, 0.25);}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2.5rem;}
.hero p {color: white; margin: .4rem 0 0; font-size: 1.15rem; opacity: .95;}
.stTabs [role="tablist"] {gap: .6rem; flex-wrap: wrap; border: none;}
[data-testid="stTab"] {background: #F4F2FF; border-radius: 999px; padding: .55rem 1.2rem; height: auto;}
[data-testid="stTab"] p {font-size: 1.02rem; font-weight: 700;}
[data-testid="stTab"][data-selected="true"] {background: #6C63FF;}
[data-testid="stTab"][data-selected="true"] p {color: white;}
.stTabs .react-aria-SelectionIndicator {display: none;}
[data-testid="stMetric"] {background: #F8F7FF; border: 1px solid #E4E0FF; border-radius: 18px;
                          padding: .8rem 1rem;}
</style>
""", unsafe_allow_html=True)

SAMPLE_DIR = Path("data/sample_client")
OPENING = "Hello, I'm ready to start."


@st.cache_data
def load_universe():
    return pd.read_csv("data/asset_universe.csv")


PRICES_CACHE = Path("data/prices.csv")  # built by fetch_data.py, so the demo doesn't depend on Yahoo


CACHE_MAX_AGE = pd.Timedelta(days=5)  # older than this, prefer live prices so values stay current


def _download_prices(tickers, period):
    data = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data.dropna(how="all")


@st.cache_data(ttl=3600)
def load_prices(tickers, period="5y"):
    cached = None
    if PRICES_CACHE.exists():
        cached = pd.read_csv(PRICES_CACHE, index_col=0, parse_dates=True)
        if set(tickers) <= set(cached.columns):
            cached = cached[list(tickers)].dropna(how="all")
            if pd.Timestamp.now() - cached.index.max() <= CACHE_MAX_AGE:
                return cached
        else:
            cached = None
    try:
        live = _download_prices(tickers, period)
    except Exception:
        live = pd.DataFrame()
    # Fall back to the (stale) snapshot if Yahoo is down or rate-limited during the demo.
    if cached is not None and (live.empty or live.reindex(columns=list(tickers)).iloc[-1].isna().any()):
        return cached
    return live


QUOTE_TYPE_CLASS = {"EQUITY": "Single Stock", "ETF": "Fund (not classified)",
                    "MUTUALFUND": "Fund (not classified)", "CRYPTOCURRENCY": "Crypto"}


@st.cache_data(ttl=86400, show_spinner=False)
def lookup_asset(ticker):
    """Name, asset class and currency for any Yahoo ticker, or None if it has no price data."""
    try:
        t = yf.Ticker(ticker)
        if t.history(period="5d").empty:
            return None
        fi = t.fast_info
        try:
            name = t.info.get("shortName") or ticker
        except Exception:
            name = ticker
        return {"ticker": ticker, "name": name, "currency": fi["currency"],
                "asset_class": QUOTE_TYPE_CLASS.get(fi["quoteType"], "Other")}
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_currencies(tickers):
    out = {}
    for t in tickers:
        try:
            out[t] = yf.Ticker(t).fast_info["currency"]
        except Exception:
            out[t] = None
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def load_fx(currencies, period="5y"):
    """{currency: units per £1} for each non-GBP currency; missing ones are left out."""
    out = {}
    for cur in currencies:
        try:
            s = yf.download(fx_symbol(cur), period=period, auto_adjust=True, progress=False)["Close"]
            s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
            if not s.dropna().empty:
                out[cur] = s.dropna()
        except Exception:
            pass
    return out


# Everyone uses the host's Claude key from Streamlit secrets (Cloud "Secrets" or .streamlit/secrets.toml).
# Never commit real keys to the repo.
LLM_PROVIDER = "Anthropic (Claude)"


def _secret(name, default=""):
    try:
        return str(st.secrets.get(name, default)).strip()
    except Exception:  # no secrets file configured
        return default


# Off by default: on a shared link every visitor could load everyone else's saved interview.
# Turn on for local demos with SAVE_PROFILES = "true" in .streamlit/secrets.toml.
SAVE_PROFILES = _secret("SAVE_PROFILES").lower() == "true"


def call_llm(fn, *args):
    """Run a profiler call with the hosted Claude key, showing errors instead of crashing the demo."""
    cfg = profiler.LLMConfig(
        provider=LLM_PROVIDER,
        model=_secret("ANTHROPIC_MODEL") or profiler.PROVIDERS[LLM_PROVIDER]["default_model"],
        api_key=_secret("ANTHROPIC_API_KEY"),
        base_url=None,
    )
    if not cfg.api_key:
        st.error("The AI isn't set up yet: add ANTHROPIC_API_KEY to the app's secrets.")
        return None
    try:
        return fn(cfg, *args)
    except anthropic.AuthenticationError:
        st.error("The AI key was rejected. Check ANTHROPIC_API_KEY in the app's secrets.")
    except anthropic.RateLimitError:
        st.error("Rate limited (or out of credit). Wait a few seconds and try again.")
    except anthropic.NotFoundError:
        st.error(f"Model '{cfg.model}' wasn't found. Check ANTHROPIC_MODEL in the app's secrets.")
    except anthropic.APIStatusError as e:
        st.error(f"API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        st.error("Couldn't reach the AI service. Check your internet connection.")
    except ValueError:
        st.error("The model didn't return a usable profile. Try again.")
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
themes = universe["themes"].fillna("").str.replace(";", ", ") if "themes" in universe else ""
labels = universe["ticker"] + " – " + universe["name"] + (" (" + themes + ")").where(themes != "", "")
label_to_ticker = dict(zip(labels, universe["ticker"]))

for k, v in {"holdings": {}, "profile_msgs": [], "profile": None, "docs_text": "",
             "first_steps": None, "portfolio_summary": None, "extra_assets": {}}.items():
    st.session_state.setdefault(k, v)

# Every asset the user can hold: the starter list plus any ticker they've added themselves.
assets = pd.concat([universe, pd.DataFrame(list(st.session_state.extra_assets.values()),
                                           columns=["ticker", "name", "asset_class"])], ignore_index=True)
assets = assets.drop_duplicates("ticker")

st.markdown("""<div class="hero"><h1>🌱 Your money, first steps</h1>
<p>Get to know your attitude to risk, see where your money could go first, and test a portfolio.
No jargon, and nothing is a sales pitch.</p></div>""", unsafe_allow_html=True)

tab_profiler, tab_steps, tab_portfolio, tab_adviser = st.tabs(
    ["🙂 1. About you", "🧭 2. First steps", "📊 3. Test a portfolio", "🤝 4. Talk to an adviser"])

# ---- Tab 1: About you (risk chat) ----
with tab_profiler:
    st.caption("A short chat (about 8 questions) about how you'd feel about ups and downs. "
               "Only you see your answers unless you choose to share them with an adviser.")
    name_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
    name_col.text_input("Your first name (optional)", key="client_name", placeholder="e.g. Alex")
    sample_col.button("✨ Try a sample person", on_click=load_sample_client, width="stretch",
                      help="Fills in example notes so you can see how the chat works.")
    if SAVE_PROFILES:  # local demos only: on a shared link everyone would see everyone's profiles
        saved = list(profiler.list_profiles())
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        c1.selectbox("Saved profiles", saved, index=None, key="saved_client",
                     placeholder="No saved profiles yet" if not saved else "Choose one…")
        c2.button("Load profile", on_click=load_saved_client, disabled=not saved, width="stretch")

    with st.expander("Anything you'd like to share? (optional)", expanded=False):
        uploads = st.file_uploader("e.g. a statement or your investment history",
                                   type=["txt", "md", "csv", "pdf"], accept_multiple_files=True)
        st.text_area("Or tell us anything you'd like us to know", key="notes", height=120)

    if st.button("Start the chat", type="primary"):
        docs = [f"=== {u.name} ===\n{profiler.extract_text(u.name, u.getvalue())}" for u in uploads or []]
        if st.session_state.get("notes"):
            docs.append(st.session_state.notes)
        st.session_state.docs_text = "\n\n".join(docs)
        st.session_state.profile = None
        st.session_state.profile_nudges = 0
        msgs = [{"role": "user", "content": OPENING}]
        with st.spinner("Getting ready…"):
            reply = call_llm(profiler.chat, msgs, st.session_state.docs_text)
        if reply:
            st.session_state.profile_msgs = msgs + [{"role": "assistant", "content": reply}]
            st.rerun()

    msgs = st.session_state.profile_msgs
    for m in msgs[1:]:
        if m.get("hidden"):  # the app's own notes to the guide
            continue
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
        with st.spinner("Putting your results together…"):
            answers = call_llm(profiler.extract_answers, msgs, st.session_state.docs_text)
        if answers:
            missing = profiler.missing_items(answers)
            if missing and st.session_state.get("profile_nudges", 0) < 2:
                # Some core questions weren't covered: ask the guide to cover them before scoring.
                st.session_state.profile_nudges = st.session_state.get("profile_nudges", 0) + 1
                note = {"role": "user", "content": profiler.missing_note(missing), "hidden": True}
                with st.spinner("Just a couple more questions…"):
                    reply = call_llm(profiler.chat, msgs + [note], st.session_state.docs_text)
                if reply:
                    st.session_state.profile_msgs = msgs + [note, {"role": "assistant", "content": reply}]
                    st.rerun()
            else:
                result = profiler.build_profile(answers)
                st.session_state.profile = result
                name = st.session_state.get("client_name") or "Unnamed user"
                if SAVE_PROFILES:
                    profiler.save_profile(name, result, msgs)
                    st.toast("Saved your results")
                st.rerun()

    p = st.session_state.profile
    if p:
        st.subheader("How you feel about risk")
        st.caption("This describes you. It isn't a recommendation to buy or sell anything.")
        m1, m2, m3, m4 = st.columns(4)
        if p.get("incomplete"):
            st.warning("A few questions weren't answered, so parts of this are missing: "
                       + "; ".join(p["incomplete"]) + ". You can start the chat again to fill them in.")
        will, cap = p.get("willingness_score"), p.get("capacity_score")
        m1.metric("Risk score", f"{p['risk_score']}/7" if p.get("risk_score") else "—", p["risk_label"],
                  delta_color="off",
                  help=(f"How much ups and downs you're comfortable with: {will}/7. "
                        f"How much your situation can absorb: {cap}/7. Your score is the lower of the two.")
                  if will and cap else None)
        m2.metric("Largest fall you're OK with",
                  f"{p['max_drawdown_pct']:.0f}%" if p.get("max_drawdown_pct") is not None else "—")
        m3.metric("Horizon", f"{p['horizon_years']} years" if p.get("horizon_years") else "—")
        m4.metric("Need for cash", p["liquidity_need"].title())
        m5, m6, m7, _ = st.columns(4)
        max_loss, max_pos = p.get("max_loss_amount"), p.get("max_single_position_pct")
        m5.metric("Largest loss you could take", f"£{max_loss:,.0f}" if max_loss else "—")
        m6.metric("Most in one holding", f"{max_pos:.0f}%" if max_pos else "—")
        m7.metric("Feels losses strongly", "Yes" if p.get("loss_averse") else "No")
        st.info(p["capacity_vs_willingness"])
        left, right = st.columns(2)
        left.markdown("**What this is based on**\n" + "\n".join(f"- {r}" for r in p["rationale"]))
        if p["red_flags"]:
            right.markdown("**Worth thinking about**\n" + "\n".join(f"- {r}" for r in p["red_flags"]))

# ---- Tab 2: First steps (rule-based, no LLM) ----
with tab_steps:
    st.subheader("Where should my money go first?")
    st.caption(f"General steps for people starting out, using {TAX_YEAR} UK rules. "
               "Not a personal recommendation. Nothing here is sent anywhere.")
    with st.form("first_steps_form"):
        c1, c2, c3 = st.columns(3)
        salary = c1.number_input("Salary before tax (£ a year)", min_value=0, value=55_000, step=1_000)
        age = c2.number_input("Age", min_value=16, max_value=100, value=23)
        loan = c3.selectbox("Student loan", ["None", "Plan 1", "Plan 2", "Plan 5", "Postgraduate", "Not sure"],
                            index=2)
        c4, c5, c6 = st.columns(3)
        match = c4.number_input("Employer pension match (%, 0 if none or not sure)", 0.0, 30.0, 5.0, 0.5)
        mine = c5.number_input("What you pay into your pension (%)", 0.0, 100.0, 3.0, 0.5)
        months = c6.number_input("Easy-access savings (months of spending)", 0.0, 60.0, 1.0, 0.5)
        c7, c8, c9 = st.columns(3)
        isa_used = c7.number_input("Paid into ISAs this tax year (£)", min_value=0, value=0, step=500)
        debt = c8.radio("Any credit card or overdraft debt you pay interest on?", ["No", "Yes"], horizontal=True)
        home = c9.radio("Saving for a first home?", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Show my first steps", type="primary")
    if submitted:
        st.session_state.first_steps = {
            "salary": salary, "age": age, "student_loan": loan, "employer_match_pct": match,
            "my_pension_pct": mine, "emergency_months": months, "isa_used": isa_used,
            "high_interest_debt": debt == "Yes", "saving_for_home": home == "Yes",
        }
    if st.session_state.first_steps:
        if st.session_state.first_steps["student_loan"] == "Not sure":
            st.caption("Not sure of your loan plan? It's shown in your Student Loans Company online account.")
        icons = {DONE: "✅", NEXT: "👉"}
        for i, s in enumerate(build_checklist(st.session_state.first_steps), 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {s['step']}** {icons.get(s['status'], '🔎')} *{s['status']}*")
                st.write(s["detail"])
                st.caption(f"Source: {s['source']}")

# ---- Tab 4: Talk to an adviser (demo hand-off). Rendered before tab 3, whose st.stop() would hide it. ----
with tab_adviser:
    st.subheader("Want to talk it through with someone?")
    st.write("You can book a session with a financial adviser. You choose exactly what they see "
             "before the session; nothing is shared unless you tick it below.")
    share_profile = st.checkbox("My 'About you' results", disabled=not st.session_state.profile)
    share_steps = st.checkbox("My first-steps answers", disabled=not st.session_state.first_steps)
    share_portfolio = st.checkbox("The portfolio I tested", disabled=not st.session_state.portfolio_summary)
    email = st.text_input("Email for the booking confirmation")
    st.caption("Demo: no booking is made and nothing is sent. In the real product we'd show here who the "
               "adviser is, what the session costs, and whether we're paid for the introduction.")
    if st.button("Request a session", type="primary", disabled=not email.strip()):
        shared = {}
        if share_profile:
            shared["about_you"] = profiler.profile_for_agent(st.session_state.profile)
        if share_steps:
            shared["first_steps"] = st.session_state.first_steps
        if share_portfolio:
            shared["portfolio"] = st.session_state.portfolio_summary
        st.success("Request recorded (demo). An adviser would contact you to arrange a time.")
        with st.expander("Exactly what the adviser would see"):
            st.json(shared or {"note": "Nothing shared, just your email."})

# ---- Tab 2: Portfolio risk ----
with tab_portfolio:
    st.subheader("Build a portfolio to test")
    st.caption("Search our list of 100 shares and funds (try 'AI' or 'Pharma'), or type any Yahoo Finance ticker.")
    with st.container(border=True):
        c1, c2, c3 = st.columns([4, 1.4, 1.2], vertical_alignment="bottom")
        choice = c1.selectbox("Search assets", labels, index=None, accept_new_options=True, key="asset_search",
                              placeholder="Pick one, or type any ticker…",
                              help="Use the Yahoo Finance ticker, e.g. VUSA.L for a London-listed fund, "
                                   "AAPL for Apple.")
        qty = c2.number_input("Quantity (shares)", min_value=0.0, value=10.0, step=1.0)
        if c3.button("➕ Add", type="primary", width="stretch", disabled=choice is None):
            t = label_to_ticker.get(choice)
            if t is None:  # typed ticker that isn't in the starter list
                with st.spinner("Looking it up…"):
                    found = lookup_asset(choice.strip().upper())
                if found:
                    t = found["ticker"]
                    st.session_state.extra_assets[t] = {k: found[k] for k in ("ticker", "name", "asset_class")}
                else:
                    st.error(f"Couldn't find prices for '{choice}'. Check the ticker on Yahoo Finance.")
            if t:
                st.session_state.holdings[t] = st.session_state.holdings.get(t, 0) + qty
                st.rerun()

    profile = st.session_state.profile
    with st.container(border=True):
        if profile:
            score = profile.get("risk_score")
            st.markdown(f"🙂 **{st.session_state.get('client_name') or 'You'}: "
                        f"{profile['risk_label']}{f' risk ({score}/7)' if score else ''}**")
            # Parts of a profile can be missing if some chat questions weren't answered.
            fall, years = profile.get("max_drawdown_pct"), profile.get("horizon_years")
            st.caption(f"Largest fall you're comfortable with: {f'{fall:.0f}%' if fall is not None else '—'} · "
                       f"Horizon: {f'{years} years' if years else '—'} · Need for cash: {profile['liquidity_need']}")
            risk_tolerance, horizon = profile["risk_label"], years or 10
        else:
            st.markdown("🙂 **About you**: do the chat in tab 1, or set these roughly yourself.")
            r1, r2 = st.columns(2)
            risk_tolerance = r1.select_slider("Risk tolerance", ["Low", "Medium", "High"], value="Medium")
            horizon = r2.slider("Investment horizon (years)", 1, 30, 10)

    st.subheader("Your holdings")
    if not st.session_state.holdings:
        st.info("👆 Add your first holding above to get started.")
        st.stop()

    holdings_df = pd.DataFrame(
        {"ticker": list(st.session_state.holdings), "quantity": list(st.session_state.holdings.values())}
    ).merge(assets, on="ticker", how="left")
    holdings_df["name"] = holdings_df["name"].fillna(holdings_df["ticker"])
    holdings_df["asset_class"] = holdings_df["asset_class"].fillna("Other")
    currencies = get_currencies(tuple(sorted(set(holdings_df["ticker"]) | {BENCHMARK})))
    holdings_df["currency"] = holdings_df["ticker"].map(currencies).fillna("Unknown")

    edited = st.data_editor(
        holdings_df[["ticker", "name", "asset_class", "currency", "quantity"]],
        disabled=["ticker", "name", "asset_class", "currency"],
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
    with st.spinner("Fetching prices and exchange rates…"):
        local_prices = load_prices(tickers)
        fx = load_fx(tuple(sorted({c for c in currencies.values() if needs_fx(c)})))
    # Convert each day's price at that day's rate, so exchange-rate swings count as risk.
    prices, failed = to_gbp(local_prices, currencies, fx)
    prices = prices.ffill()  # UK and US markets close on different holidays
    if failed:
        st.warning("Left out because we couldn't get a reliable exchange rate or currency: "
                   + ", ".join(failed) + ". The figures below don't include them.")
    if BENCHMARK not in prices:
        st.error("Couldn't convert the benchmark to pounds right now. Try again in a minute.")
        st.stop()

    latest = prices.ffill().iloc[-1]
    edited = edited[(edited["quantity"] > 0) & edited["ticker"].isin(prices.columns)].copy()
    if edited.empty:
        st.stop()
    edited["price"] = edited["ticker"].map(latest)
    edited["value"] = edited["quantity"] * edited["price"]
    weights = edited.set_index("ticker")["value"] / edited["value"].sum()
    portfolio_value = edited["value"].sum()

    metrics = compute_metrics(
        prices=prices,
        weights=weights,
        asset_classes=assets.set_index("ticker")["asset_class"],
        sectors=universe.set_index("ticker")["sector"].reindex(weights.index).fillna("Other")
        if "sector" in universe else None,
        themes=universe.set_index("ticker")["themes"] if "themes" in universe else None,
        benchmark_prices=prices[BENCHMARK],
        portfolio_value=portfolio_value,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio value", f"£{portfolio_value:,.0f}",
              help="Today's value in pounds at today's exchange rates. It changes when exchange rates move, "
                   "even if prices don't.")
    c2.metric("Risk score (SRRI)", f"{metrics['srri']['score']} / 7",
              help=f"Annualised weekly volatility: {metrics['srri']['annualised_volatility']:.1%}")
    c3.metric("Downside volatility", f"{metrics['downside_volatility']:.1%}")
    c4.metric("Sharpe ratio", f"{metrics['sharpe_ratio']:.2f}", help=f"Risk-free rate {metrics['risk_free_rate']:.0%}")

    c5, c6, c7, c8 = st.columns(4)
    var = metrics["value_at_risk"]
    c5.metric("1-day VaR (95%)", f"£{var['var_1d_amount']:,.0f}",
              help=f"On 1 day in 20 you'd expect to lose at least {var['var_1d']:.2%}. "
                   f"Average loss on those days: {var['cvar_1d']:.2%}")
    dd = metrics["drawdown"]
    c6.metric("Max drawdown", f"{dd['max_drawdown']:.1%}", help=f"{dd['peak_date']} → {dd['trough_date']}")
    c7.metric(f"Beta vs {BENCHMARK}", f"{metrics['beta']:.2f}")
    c8.metric("Effective holdings", f"{metrics['effective_holdings']:.1f} of {metrics['num_holdings']}")

    # Currency uncertainty: how much of the portfolio isn't in pounds, and what that adds to risk.
    cr = currency_risk(local_prices[weights.index], prices, weights, currencies, fx, portfolio_value)
    if cr["foreign_share"] > 0:
        st.subheader("Exchange-rate risk")
        st.caption("Risk figures above are in pounds and already include past exchange-rate moves. "
                   "Exchange rates can move more in future than they have in the past five years.")
        f1, f2, f3 = st.columns(3)
        f1.metric("Not in pounds", f"{cr['foreign_share']:.0%}")
        f2.metric("Yearly swings, in pounds", f"{cr['volatility_gbp']:.1%}",
                  f"{cr['volatility_gbp'] - cr['volatility_local']:+.1%} from exchange rates", delta_color="off",
                  help=f"In the assets' own currencies the swings would be {cr['volatility_local']:.1%} a year.")
        f3.metric(f"If the pound moved {cr['shock']:.0%}", f"± £{cr['shock_amount']:,.0f}",
                  help="Change in today's value from exchange rates alone, with prices unchanged.")
        rows = [{"Currency": c, "Share of portfolio": f"{w:.0%}",
                 "Yearly swing vs £": f"{cr['rates'][c]['yearly_volatility']:.1%}" if c in cr["rates"] else "—",
                 "Worst fall vs £ (5 years)": f"{cr['rates'][c]['worst_fall']:.1%}" if c in cr["rates"] else "—"}
                for c, w in cr["exposure"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Grouped by the currency each asset is priced in. A fund priced in pounds can still hold "
                   "overseas shares (e.g. a UK-listed S&P 500 fund), so it also moves with exchange rates. "
                   "That is already counted in the risk figures, but not in the 'Not in pounds' share.")

    st.session_state.portfolio_summary = {
        "holdings": edited.set_index("ticker")["quantity"].to_dict(),
        "srri": metrics["srri"]["score"], "max_drawdown": round(dd["max_drawdown"], 4),
    }

    # Consumer view: numbers beside the user's own stated limits, never a suitability verdict
    # (a verdict on specific holdings risks being regulated advice).
    profile = st.session_state.profile
    if profile:
        st.subheader("This portfolio next to what you told us")
        st.caption("A comparison with your own answers, not a recommendation to buy, sell or hold anything.")
        checks = profiler.check_suitability(profile, metrics, assets.set_index("ticker")["asset_class"].to_dict())
        st.dataframe(pd.DataFrame([{"What": c["check"], "You said": c["client"], "This portfolio": c["portfolio"],
                                    "Compared with you": "Within what you said" if c["ok"]
                                    else "Beyond what you said"} for c in checks]),
                     hide_index=True, width="stretch")
    else:
        st.info("Do the 'About you' chat to see this portfolio next to your own limits.")

    left, right = st.columns(2)
    rc = pd.DataFrame(metrics["risk_contribution"]).T.rename_axis("ticker").reset_index()
    rc_long = rc.melt(id_vars="ticker", value_vars=["weight", "risk_contribution"], var_name="measure")
    left.plotly_chart(
        px.bar(rc_long, x="ticker", y="value", color="measure", barmode="group",
               title="Share of value vs share of risk"),
        width="stretch",
    )
    exposure = pd.Series(metrics["exposure_by_class"], name="weight").rename_axis("asset_class").reset_index()
    right.plotly_chart(px.pie(exposure, names="asset_class", color="asset_class", values="weight", hole=0.45,
                                     title="Exposure by asset class"),
                       width="stretch")

    if metrics.get("exposure_by_sector") or metrics.get("exposure_by_theme"):
        left, right = st.columns(2)
        if metrics.get("exposure_by_sector"):
            sectors = pd.Series(metrics["exposure_by_sector"], name="weight").rename_axis("sector").reset_index()
            left.plotly_chart(px.pie(sectors, names="sector", color="sector", values="weight", hole=0.45,
                                     title="Exposure by sector"),
                              width="stretch")
        if metrics.get("exposure_by_theme"):
            themes_df = pd.Series(metrics["exposure_by_theme"], name="weight").rename_axis("theme").reset_index()
            fig = px.bar(themes_df, x="weight", y="theme", orientation="h",
                         title="% of portfolio exposed to each theme")
            fig.update_layout(xaxis_tickformat=".0%", yaxis={"categoryorder": "total ascending"})
            right.plotly_chart(fig, width="stretch")
            right.caption("Themes overlap (e.g. Nvidia is both AI and Semiconductors), so these can add up to more than 100%.")

    with st.expander("Raw metrics (sent to the AI agent)"):
        st.json(metrics)

    st.subheader("AI feedback")
    st.info(f"Agent summary goes here (risk tolerance: {risk_tolerance}, horizon: {horizon}y).")
