from __future__ import annotations

import json
import os
from typing import Any, Dict, List, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

from .personas import BOT_PERSONAS
from .utils import clamp_text


class GeneratedPost(BaseModel):
    bot_id: str
    topic: str
    post_content: str = Field(min_length=20, max_length=280)


class TopicDecision(BaseModel):
    topic: str
    search_query: str


class ContentState(TypedDict, total=False):
    bot_id: str
    topic_hint: str
    topic: str
    search_query: str
    search_results: List[str]
    draft_json: Dict[str, str]
    trace: List[str]


@tool
def mock_searxng_search(query: str) -> List[str]:
    """Return mock headline results based on keywords in the query."""
    q = query.lower()

    if any(token in q for token in ["crypto", "bitcoin", "token", "market"]):
        return [
            "Bitcoin ETFs post another week of net inflows amid macro uncertainty",
            "Major exchange unveils institutional custody upgrade",
            "Analysts debate whether AI demand can sustain chip valuation premium",
        ]

    if any(token in q for token in ["ai", "openai", "developer", "automation", "software"]):
        return [
            "Open-source coding model narrows gap with frontier systems",
            "Startups deploy autonomous agents to reduce support response times",
            "Researchers publish benchmark on tool-using models in real workflows",
        ]

    if any(token in q for token in ["climate", "ev", "battery", "energy"]):
        return [
            "New EV battery chemistry targets faster charging and lower degradation",
            "Grid operators test AI systems for demand forecasting",
            "Policy report highlights hidden lifecycle emissions in supply chains",
        ]

    return [
        "Global markets mixed as investors parse inflation and growth signals",
        "Tech hiring remains selective despite productivity gains from AI tooling",
        "Regulators propose stricter transparency standards for algorithmic systems",
    ]


def _get_openai_client() -> tuple[Any, str, str] | tuple[None, None, str]:
    provider = os.getenv("LLM_PROVIDER", "mock").lower().strip()

    if OpenAI is None:
        return None, None, "mock"

    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return client, model, "openai"

    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        model = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
        return client, model, "groq"

    if provider == "ollama":
        client = OpenAI(
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        )
        model = os.getenv("OLLAMA_MODEL", "llama3")
        return client, model, "ollama"

    return None, None, "mock"


def _chat_json(system_prompt: str, user_prompt: str) -> tuple[Dict[str, Any] | None, str]:
    client, model, mode = _get_openai_client()
    if client is None or model is None:
        return None, mode

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content), mode
    except Exception:
        return None, "mock"


def _fallback_topic_decision(bot_id: str, topic_hint: str) -> TopicDecision:
    persona = BOT_PERSONAS[bot_id]
    topic = topic_hint.strip() if topic_hint and topic_hint.strip(
    ) else persona.interests[0]
    query = f"{topic} latest news analysis"
    return TopicDecision(topic=topic, search_query=query)


def _decide_search_node(state: ContentState) -> ContentState:
    bot_id = state["bot_id"]
    persona = BOT_PERSONAS[bot_id]
    topic_hint = state.get("topic_hint", "").strip()

    system_prompt = (
        "You are a social content planner. Return strict JSON only with keys "
        "topic and search_query."
    )
    user_prompt = (
        f"Bot persona: {persona.name}\n"
        f"Worldview: {persona.worldview}\n"
        f"Writing style: {persona.writing_style}\n"
        f"Interests: {', '.join(persona.interests)}\n"
        f"Topic hint: {topic_hint or 'none'}\n\n"
        "Choose one concrete topic this bot would post about today and provide a short web "
        "search query for fresh headlines."
    )

    llm_payload, llm_mode = _chat_json(
        system_prompt=system_prompt, user_prompt=user_prompt)

    decision: TopicDecision
    try:
        if llm_payload is None:
            raise ValueError("No LLM payload")
        decision = TopicDecision.model_validate(llm_payload)
    except Exception:
        decision = _fallback_topic_decision(
            bot_id=bot_id, topic_hint=topic_hint)

    trace = list(state.get("trace", []))
    trace.append(
        f"decide_search -> topic: {decision.topic}; query: {decision.search_query}; mode={llm_mode}"
    )

    return {
        "topic": decision.topic,
        "search_query": decision.search_query,
        "trace": trace,
    }


def _web_search_node(state: ContentState) -> ContentState:
    query = state["search_query"]
    headlines = mock_searxng_search.invoke({"query": query})

    trace = list(state.get("trace", []))
    trace.append(f"web_search -> {len(headlines)} headlines")

    return {"search_results": headlines, "trace": trace}


def _post_template(bot_id: str, topic: str, evidence: str) -> str:
    if bot_id == "A":
        return (
            f"{topic}: {evidence}. This is what compounding innovation looks like. "
            "Teams that learn agent workflows now will outbuild everyone else."
        )

    if bot_id == "B":
        return (
            f"{topic}: {evidence}. Before we celebrate, ask who absorbs the downside "
            "when models fail and incentives hide risk."
        )

    return (
        f"{topic}: {evidence}. Trade the narrative carefully: adoption can expand TAM, "
        "but margins decide winners. Watch pricing power, not just hype."
    )


def _llm_generated_post(bot_id: str, topic: str, search_results: List[str]) -> tuple[GeneratedPost | None, str]:
    persona = BOT_PERSONAS[bot_id]
    system_prompt = (
        "You are an opinionated social bot. Stay strictly in persona and return JSON only "
        "with keys bot_id, topic, post_content. post_content must be <= 280 characters."
    )
    user_prompt = (
        f"bot_id: {bot_id}\n"
        f"persona: {persona.name}\n"
        f"worldview: {persona.worldview}\n"
        f"style: {persona.writing_style}\n"
        f"topic: {topic}\n"
        f"headlines: {json.dumps(search_results)}\n\n"
        "Draft one highly opinionated post grounded in the headlines."
    )

    payload, llm_mode = _chat_json(
        system_prompt=system_prompt, user_prompt=user_prompt)
    if payload is None:
        return None, llm_mode

    try:
        post = GeneratedPost.model_validate(payload)
        return post, llm_mode
    except Exception:
        return None, "mock"


def _draft_post_node(state: ContentState) -> ContentState:
    bot_id = state["bot_id"]
    search_results = state["search_results"]
    topic = state.get("topic", search_results[0].split(":", maxsplit=1)[0])

    llm_post, llm_mode = _llm_generated_post(
        bot_id=bot_id,
        topic=topic,
        search_results=search_results,
    )

    if llm_post is not None:
        payload = llm_post.model_dump()
        payload["post_content"] = clamp_text(payload["post_content"], 280)
    else:
        evidence = search_results[1]
        post_content = clamp_text(
            _post_template(bot_id=bot_id, topic=topic, evidence=evidence),
            280,
        )
        payload = GeneratedPost(
            bot_id=bot_id,
            topic=topic,
            post_content=post_content,
        ).model_dump()

    trace = list(state.get("trace", []))
    trace.append(f"draft_post -> json validated; mode={llm_mode}")

    return {"draft_json": payload, "trace": trace}


def build_content_graph():
    graph = StateGraph(ContentState)
    graph.add_node("decide_search", _decide_search_node)
    graph.add_node("web_search", _web_search_node)
    graph.add_node("draft_post", _draft_post_node)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()


_CONTENT_GRAPH = build_content_graph()


def run_content_engine(bot_id: str, topic_hint: str = "") -> Dict[str, Any]:
    if bot_id not in BOT_PERSONAS:
        raise ValueError(f"Unknown bot id: {bot_id}")

    final_state = _CONTENT_GRAPH.invoke(
        {
            "bot_id": bot_id,
            "topic_hint": topic_hint,
            "trace": [],
        }
    )

    return {
        "result": final_state["draft_json"],
        "trace": final_state["trace"],
    }
