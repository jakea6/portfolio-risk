"""Client risk profiler: a Claude-powered interview that turns client documents
and answers into a structured risk profile for the portfolio risk calculator."""

import io
import json
from dataclasses import dataclass

import anthropic
import openai
from pypdf import PdfReader

READY_MARKER = "PROFILE_READY"

SYSTEM_PROMPT = f"""You are a client risk profiler working for a wealth manager. You are talking directly \
to the CLIENT (not the adviser). Your job is to determine their true tolerance for investment risk.

You have the client's documents (meeting minutes, adviser notes, investment history) below. Use them.

How to run the interview:
- First message: greet the client warmly, give a 2-3 sentence summary of what their documents suggest \
about them, and point out any gap between what they SAY about risk and what they have actually DONE \
(e.g. selling in a crash). Then ask your first question.
- Ask exactly ONE question per message. Keep messages short (under 120 words). Plain English, no jargon.
- Cover these areas over about 6-8 questions, adapting to their answers:
  1. Capacity for risk: time horizon, income stability, emergency savings, upcoming large expenses, dependants.
  2. Willingness, quantitative: e.g. "If your £100,000 portfolio fell to £X, at what X would you sell?"
  3. Willingness, thought experiments: e.g. "Would you rather a guaranteed £5,000, or a 50/50 chance of \
£0 or £12,000?"
  4. Practical consequences: would they downsize their home, delay retirement, or cut spending if \
investments went badly? How would a big loss change their life?
  5. Past behaviour: probe specific episodes from the investment history.
- When documents and answers conflict, weight actual past behaviour more heavily than stated preferences, \
and gently tell the client you are doing so.
- Do not give investment advice or recommend products.
- Once you have enough evidence (normally after 6-8 answers), thank the client, give a one-paragraph \
plain-English summary of their risk profile, and end that final message with the exact token {READY_MARKER} \
on its own line. Never use that token before then."""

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
    },
    "required": ["risk_score", "risk_label", "max_drawdown_pct", "horizon_years", "liquidity_need",
                 "capacity_vs_willingness", "rationale", "red_flags"],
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
        system=("You are a risk analyst. From the client documents and interview transcript, produce the "
                "client's risk profile. Weight demonstrated past behaviour over stated preferences.\n\n"
                + _docs_block(docs_text)),
        messages=[{"role": "user", "content": f"<interview_transcript>\n{transcript}\n</interview_transcript>"}],
        max_tokens=4000,
        schema=PROFILE_SCHEMA,
    )
    profile = _parse_json(text)
    # Fill anything a less strict model left out, so the UI never crashes.
    defaults = {"risk_score": 4, "risk_label": "Balanced", "max_drawdown_pct": 20, "horizon_years": 10,
                "liquidity_need": "medium", "capacity_vs_willingness": "", "rationale": [], "red_flags": []}
    return {**defaults, **profile}
