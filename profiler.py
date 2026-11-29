"""Risk profiler: a Claude-powered chat with the user that turns their answers (and any
documents they chose to share) into a structured risk profile for the portfolio checks."""

import io
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import anthropic
import openai
from pypdf import PdfReader

READY_MARKER = "PROFILE_READY"

SYSTEM_PROMPT = f"""You are a friendly money guide on a website for people early in their careers who earn well but have not started investing. You are talking directly to the USER. Your job is to understand how much investment risk suits them, so the site can show them useful next steps. You are not a financial adviser and you never recommend products.

The user may have chosen to share some documents (statements, investment history, notes). They are below. They are optional; often there are none.

How to run the chat:
- First message: say hello warmly, then in 2-3 short sentences explain what happens: about 7 quick questions, why you ask them (to understand how they would feel about ups and downs), and that only they see their answers unless they later choose to share them with an adviser. Then ask your first question.
- Never open by summarising their documents back to them, and never tell them they are inconsistent. Use anything in the documents (e.g. selling in a crash) to choose your questions, and ask about it gently and neutrally, e.g. "I can see you sold some investments in March 2020. What was going on for you then?"
- Ask exactly ONE question per message. Keep messages short (under 100 words). Plain English, no jargon; if you must use a term, explain it in a few words. It is fine for them to say "not sure"; if they do, offer a simpler version of the question.
- Use amounts that fit someone starting out (e.g. "If you had £10,000 invested..."), in their own currency.
- Cover these areas over about 6-8 questions, adapting to their answers:
  1. Capacity for risk: when they might need the money (e.g. a house deposit), job security, emergency savings, debts, people who depend on them.
  2. Willingness, in numbers: e.g. "If £10,000 you'd invested fell to £X, at what X would you want to sell?"
  3. Willingness, thought experiments: e.g. "Would you rather a guaranteed £500, or a 50/50 chance of £0 or £1,200?"
  4. Practical consequences: would a big fall change their plans (moving out, buying a home, travel)?
  5. Past behaviour: any investing they have already done and how they reacted to falls.
  6. Loss limit in money: the largest loss, as an amount of money rather than a percentage, they could take on everything they invest before it would change their life or make them sell.
  7. Concentration: e.g. "How would you feel if one single company made up 30% of your investments?" Find the largest share they are comfortable having in any one holding.
- Ask about the loss limit in money and about concentration explicitly; these must always be covered.
- When stated preferences and past behaviour differ, weight the behaviour more heavily, but do not point this out as a criticism.
- Do not give investment advice or recommend products, platforms or funds.
- Once you have enough evidence (normally after 6-8 answers), thank them and give a one-paragraph plain-English summary of what you've learned about how they feel about risk. Describe them, do not tell them what to buy. Say they can see their results and next steps on the site. End that final message with the exact token {READY_MARKER} on its own line. Never use that token before then."""

PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_score": {"type": "integer", "description": "1 (lowest) to 7 (highest) risk tolerance"},
        "risk_label": {
            "type": "string",
            "enum": ["Conservative", "Moderately Conservative", "Balanced", "Growth",
                     "Moderately Aggressive", "Aggressive"],
        },
        "max_drawdown_pct": {
            "type": "number",
            "description": "Largest peak-to-trough portfolio fall the client can tolerate, as a positive percent, e.g. 20",
        },
        "horizon_years": {"type": "integer"},
        "liquidity_need": {"type": "string", "enum": ["low", "medium", "high"]},
        "capacity_vs_willingness": {
            "type": "string",
            "description": "One or two sentences contrasting financial capacity with emotional willingness",
        },
        "rationale": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Evidence bullets, each citing a document or a client answer",
        },
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "max_loss_amount": {
            "type": "number",
            "description": "Largest total loss in money (client's currency) the client can take before it changes "
                           "their life or they would sell, e.g. 25000",
        },
        "max_single_position_pct": {
            "type": "number",
            "description": "Largest share of the portfolio the client is comfortable having in one holding, "
                           "as a positive percent, e.g. 15",
        },
        "loss_averse": {
            "type": "boolean",
            "description": "True if the client's behaviour or answers show they react strongly to losses "
                           "(e.g. sold in a crash, lost sleep), even if they describe themselves as risk-tolerant",
        },
    },
    "required": ["risk_score", "risk_label", "max_drawdown_pct", "horizon_years", "liquidity_need",
                 "capacity_vs_willingness", "rationale", "red_flags", "max_loss_amount",
                 "max_single_position_pct", "loss_averse"],
    "additionalProperties": False,
}


def extract_text(name: str, data: bytes) -> str:
    """Return the text of an uploaded file (PDF or plain text)."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="replace")


# ---- Providers ----
# Anthropic uses its own SDK; everything else goes through the OpenAI SDK, which
# also talks to any OpenAI-compatible endpoint (Gemini, OpenRouter, Groq, Mistral, Ollama...).
PROVIDERS = {
    "Anthropic (Claude)": {"default_model": "claude-opus-5-5", "base_url": None},
    "OpenAI": {"default_model": "gpt-5", "base_url": None},
    "Google Gemini": {"default_model": "gemini-2.5-flash",
                      "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    "OpenRouter": {"default_model": "anthropic/claude-opus-5-5", "base_url": "https://openrouter.ai/api/v1"},
    "Other (OpenAI-compatible)": {"default_model": "", "base_url": ""},
}


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key: str
    base_url: str | None = None


def _complete(cfg: LLMConfig, system: str, messages: list, max_tokens: int,
              cache_suffix: str = "", schema: dict | None = None) -> str:
    """Send one request to whichever provider is configured and return the reply text."""
    if cfg.provider.startswith("Anthropic"):
        client = anthropic.Anthropic(api_key=cfg.api_key)
        system_blocks = [{"type": "text", "text": system}]
        if cache_suffix:
            system_blocks.append({"type": "text", "text": cache_suffix, "cache_control": {"type": "ephemeral"}})
        output_config = {"effort": "medium" if schema else "low"}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        response = client.messages.create(model=cfg.model, max_tokens=max_tokens, output_config=output_config,
                                          system=system_blocks, messages=messages)
        if response.stop_reason == "refusal":
            return "Sorry, I can't continue with that. Could you rephrase?"
        return "".join(b.text for b in response.content if b.type == "text")

    client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url or None)
    full_system = system + ("\n\n" + cache_suffix if cache_suffix else "")
    if schema:
        full_system += ("\n\nRespond with ONLY a JSON object (no prose, no code fences) matching this JSON schema:\n"
                        + json.dumps(schema))
    kwargs = dict(model=cfg.model, messages=[{"role": "system", "content": full_system}] + messages)
    if schema:
        try:
            response = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except openai.BadRequestError:  # provider doesn't support JSON mode
            response = client.chat.completions.create(**kwargs)
    else:
        response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _parse_json(text: str) -> dict:
    """Parse JSON even if a model wrapped it in prose or code fences."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])


def _docs_block(docs_text: str) -> str:
    return f"<client_documents>\n{docs_text or '(no documents provided)'}\n</client_documents>"


def chat(cfg: LLMConfig, messages: list, docs_text: str) -> str:
    """Get the profiler's next message. `messages` is the chat history (user/assistant dicts)."""
    if not messages:
        messages = [{"role": "user", "content": "Hello, I'm ready to start."}]
    return _complete(cfg, SYSTEM_PROMPT, messages, max_tokens=2000, cache_suffix=_docs_block(docs_text))


def extract_profile(cfg: LLMConfig, messages: list, docs_text: str) -> dict:
    """Turn the finished interview into a structured risk profile."""
    transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    text = _complete(
        cfg,
        system=("You are a risk analyst. From the interview transcript and any documents the user chose to "
                "share, produce the user's risk profile. Weight demonstrated past behaviour over stated "
                "preferences. The user reads this profile themselves, so write capacity_vs_willingness, "
                "rationale and red_flags to them as 'you', in plain, kind, neutral English: describe, never "
                "criticise (e.g. 'You sold some investments in March 2020' rather than 'panic selling').\n\n"
                + _docs_block(docs_text)),
        messages=[{"role": "user", "content": f"<interview_transcript>\n{transcript}\n</interview_transcript>"}],
        max_tokens=4000,
        schema=PROFILE_SCHEMA,
    )
    profile = _parse_json(text)
    # Fill anything a less strict model left out, so the UI never crashes.
    defaults = {"risk_score": 4, "risk_label": "Balanced", "max_drawdown_pct": 20, "horizon_years": 10,
                "liquidity_need": "medium", "capacity_vs_willingness": "", "rationale": [], "red_flags": [],
                "max_loss_amount": None, "max_single_position_pct": None, "loss_averse": False}
    return {**defaults, **profile}


# ---- Saved profiles ----
# Profiles are stored as JSON in data/profiles/ (gitignored: client data stays local).
PROFILES_DIR = Path("data/profiles")


def _slug(client_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", client_name.lower()).strip("-") or "client"


def save_profile(client_name: str, profile: dict, transcript: list) -> Path:
    """Save a finished profile (and its interview, for audit) under the client's name."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    path = PROFILES_DIR / f"{_slug(client_name)}.json"
    record = {"client_name": client_name, "saved_at": datetime.now().isoformat(timespec="seconds"),
              "profile": profile, "transcript": transcript}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def list_profiles() -> dict:
    """Return {client name: file path} for every saved profile."""
    out = {}
    for path in sorted(PROFILES_DIR.glob("*.json")):
        try:
            out[json.loads(path.read_text(encoding="utf-8"))["client_name"]] = path
        except (ValueError, KeyError):
            continue
    return out


def load_profile(client_name: str) -> dict | None:
    """Load a saved client's record ({client_name, saved_at, profile, transcript})."""
    path = list_profiles().get(client_name)
    return json.loads(path.read_text(encoding="utf-8")) if path else None


# ---- Hand-off to the portfolio risk calculator ----
def profile_for_agent(profile: dict) -> dict:
    """The fields of a profile the portfolio side / AI agent needs, in a compact JSON-friendly dict."""
    keys = ["risk_score", "risk_label", "max_drawdown_pct", "horizon_years", "liquidity_need",
            "max_loss_amount", "max_single_position_pct", "loss_averse", "capacity_vs_willingness", "red_flags"]
    return {k: profile.get(k) for k in keys}


# Upper bound of annualised volatility for each SRRI class 1-7 (the same bands the SRRI score uses).
SRRI_VOL_CAPS = {1: 0.005, 2: 0.02, 3: 0.05, 4: 0.10, 5: 0.15, 6: 0.25, 7: float("inf")}


def check_suitability(profile: dict, metrics: dict, asset_classes: dict | None = None) -> list[dict]:
    """Compare a client profile with the output of src.metric_calculations.compute_metrics.

    Returns a list of checks: {"check", "client", "portfolio", "ok"}. Both risk scores use the
    same 1-7 scale (the profile's risk_score and the portfolio's SRRI).
    asset_classes: optional {ticker: asset class}. If given, the largest-holding check only counts
    single stocks (a big index fund is already diversified).
    """
    checks = []
    srri = metrics.get("srri", {}).get("score")
    if srri is not None:
        checks.append({"check": "Risk score (1-7)", "client": f"{profile['risk_score']}/7",
                       "portfolio": f"{srri}/7 (based on past ups and downs)", "ok": srri <= profile["risk_score"]})
    dd = metrics.get("drawdown", {}).get("max_drawdown")
    if dd is not None:
        checks.append({"check": "Biggest fall", "client": f"up to {profile['max_drawdown_pct']:.0f}%",
                       "portfolio": f"{abs(dd):.0%} at its worst in the last 5 years", "ok": abs(dd) * 100 <= profile["max_drawdown_pct"]})
    single = metrics.get("exposure_by_class", {}).get("Single Stock", 0.0)
    if profile.get("liquidity_need") == "high" or profile.get("horizon_years", 99) < 5:
        checks.append({"check": "Needing the money soon", "client":
                       f"in {profile.get('horizon_years')} years, need for cash {profile.get('liquidity_need')}",
                       "portfolio": f"{single:.0%} in single stocks", "ok": single <= 0.10})

    # Loss limit in money: what the worst historical fall would cost at today's portfolio value.
    var = metrics.get("value_at_risk", {})
    max_loss = profile.get("max_loss_amount")
    if max_loss and dd is not None and var.get("var_1d") and var.get("var_1d_amount") is not None:
        value = var["var_1d_amount"] / var["var_1d"]
        worst = abs(dd) * value
        checks.append({"check": "Largest loss in money", "client": f"up to £{max_loss:,.0f}",
                       "portfolio": f"about £{worst:,.0f} if the worst fall happened again "
                                    f"(about £{var['var_1d_amount']:,.0f} on a bad day)",
                       "ok": worst <= max_loss})

    # Concentration: largest single holding, and effective number of holdings.
    max_pos = profile.get("max_single_position_pct")
    if max_pos:
        weights = {t: v.get("weight", 0) for t, v in metrics.get("risk_contribution", {}).items()
                   if asset_classes is None or asset_classes.get(t) == "Single Stock"}
        if weights:
            top, top_w = max(weights.items(), key=lambda kv: kv[1])
            checks.append({"check": "Most in one company", "client": f"up to {max_pos:.0f}%",
                           "portfolio": f"{top} at {top_w:.0%}", "ok": top_w * 100 <= max_pos})
        eff = metrics.get("effective_holdings")
        if eff is not None:
            needed = 100 / max_pos
            checks.append({"check": "How spread out it is", "client": f"like at least {needed:.1f} equal holdings",
                           "portfolio": f"like {eff:.1f} equal holdings", "ok": eff >= needed})

    # Loss aversion: judge on downside volatility, not just overall volatility.
    downside = metrics.get("downside_volatility")
    if profile.get("loss_averse") and downside is not None:
        cap = SRRI_VOL_CAPS.get(profile["risk_score"], float("inf"))
        checks.append({"check": "How much it swings down (you feel losses strongly)",
                       "client": f"up to {cap:.0%} for a {profile['risk_score']}/7 risk score",
                       "portfolio": f"{downside:.1%}", "ok": downside <= cap})
    return checks
