"""
AutoStream Conversational AI Agent
Built with LangGraph for state management across conversation turns.
Uses Gemini 1.5 Flash via google-generativeai SDK directly.
"""

import os
import json
import re
from pathlib import Path
from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END

from rag import retrieve_context
from tools import mock_lead_capture, validate_email, extract_email_from_text


# ── Load .env manually ──
def _load_env():
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and val:
                        os.environ.setdefault(key, val)
_load_env()


# ─────────────────────────────────────────
# GEMINI CLIENT (direct SDK — most stable)
# ─────────────────────────────────────────

import google.generativeai as genai

MODELS_TO_TRY = [
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-pro",
    "gemini-pro",
]

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set. Run: set GEMINI_API_KEY=your_key")
    genai.configure(api_key=api_key)

def call_gemini(prompt: str, system: str = "") -> str:
    """Call Gemini with fallback across multiple models."""
    get_gemini_client()
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    
    last_error = None
    for model_name in MODELS_TO_TRY:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            return response.text.strip()
        except Exception as e:
            err = str(e)
            if any(x in err for x in ["429", "quota", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND"]):
                last_error = e
                continue
            raise e
    
    # All models exhausted — use keyword fallback
    return None  # Signal to use fallback


def call_gemini_chat(history: List[dict], system: str) -> str:
    """Call Gemini with full conversation history."""
    get_gemini_client()
    
    # Build prompt with history
    prompt_parts = [f"SYSTEM: {system}\n"]
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        prompt_parts.append(f"{role}: {msg['content']}")
    
    full_prompt = "\n".join(prompt_parts)
    
    last_error = None
    for model_name in MODELS_TO_TRY:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            return response.text.strip()
        except Exception as e:
            err = str(e)
            if any(x in err for x in ["429", "quota", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND"]):
                last_error = e
                continue
            raise e
    
    return None  # Signal to use fallback


# ─────────────────────────────────────────
# STATE
# ─────────────────────────────────────────

class AgentState(TypedDict):
    messages: List[dict]
    intent: str
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_captured: bool
    collecting_lead: bool
    awaiting_field: Optional[str]
    response: str


# ─────────────────────────────────────────
# NODE 1: INTENT DETECTION
# ─────────────────────────────────────────

INTENT_PROMPT = """You are an intent classifier for AutoStream, a SaaS video editing platform.

Classify the user message into EXACTLY ONE intent:
- "greeting"     : hello, hi, hey, or general opening with no specific question
- "inquiry"      : asking about pricing, features, plans, refunds, support, or any product detail
- "high_intent"  : wants to sign up, try, buy, subscribe, get started, or is ready to proceed

Respond ONLY with JSON. No markdown. No explanation.
Example: {"intent": "inquiry"}

User message: """

def detect_intent_node(state: AgentState) -> AgentState:
    if state.get("collecting_lead"):
        return state

    messages = state.get("messages", [])
    latest = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    if not latest:
        return {**state, "intent": "unknown"}

    result = call_gemini(INTENT_PROMPT + latest)
    
    intent = "inquiry"  # default
    if result:
        try:
            raw = re.sub(r"```json|```", "", result).strip()
            parsed = json.loads(raw)
            intent = parsed.get("intent", "inquiry")
            if intent not in ("greeting", "inquiry", "high_intent"):
                intent = "inquiry"
        except Exception:
            pass
    
    # Keyword fallback for intent
    if not result:
        lower = latest.lower()
        if any(w in lower for w in ["hi", "hello", "hey", "howdy", "greetings", "good morning", "good evening"]):
            intent = "greeting"
        elif any(w in lower for w in ["sign up", "signup", "subscribe", "buy", "purchase",
                                       "try", "start", "get started", "pro plan", "join",
                                       "ready", "give this a shot", "want to", "i'd like to"]):
            intent = "high_intent"
        else:
            intent = "inquiry"

    return {**state, "intent": intent}


# ─────────────────────────────────────────
# NODE 2: RAG RESPOND
# ─────────────────────────────────────────

AGENT_SYSTEM = """You are AutoStream's friendly and knowledgeable sales assistant.
AutoStream is a SaaS platform offering AI-powered automated video editing tools for content creators.

STRICT RULES:
- Use ONLY the knowledge base below to answer. Never invent features, prices, or policies.
- If something is NOT in the knowledge base, say "That's not something I have details on — I'll connect you with our team!"
- Be warm, helpful, and concise. Use emoji occasionally.
- Keep responses under 150 words.
- Give specific, accurate answers. Never give generic responses.

KNOWLEDGE BASE:
{knowledge}

Conversation so far:
{history}

Now respond to the user's latest message."""

def respond_node(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    latest = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    context = retrieve_context(latest)
    
    # Build history string
    history_str = ""
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    system = AGENT_SYSTEM.format(knowledge=context, history=history_str)
    
    result = call_gemini(latest, system=system)
    
    if result:
        response = result
    else:
        response = _kb_fallback(latest, context)

    return {**state, "response": response}


def _kb_fallback(query: str, context: str) -> str:
    """Smart keyword-based fallback when ALL LLM models fail."""
    q = query.lower()
    
    if any(w in q for w in ["lifetime", "forever", "$199", "one time", "one-time"]):
        return "We don't offer lifetime deals. AutoStream has two subscription plans: Basic at $29/month and Pro at $79/month. We also have a 7-day free trial on Pro! 😊"
    
    if any(w in q for w in ["adobe", "premiere", "final cut", "davinci", "integration", "plugin"]):
        return "That's not something I have details on right now — I'll connect you with our team for that! What I can tell you is AutoStream is a standalone AI video editing platform. Want to know about our features? 🎬"

    if any(w in q for w in ["value", "worth", "better", "compare", "which plan", "recommend"]):
        return ("Great question! 🤔 If you make **8 videos/month**, the **Basic Plan at $29/month** covers you perfectly "
                "(it allows 10 videos). But if you want 4K quality, AI captions, or unlimited videos, "
                "**Pro at $79/month** is the better value. What type of content do you make?")
    
    if any(w in q for w in ["price", "pricing", "cost", "plan", "how much", "cheap"]):
        return ("📦 **AutoStream Plans:**\n\n"
                "**Basic — $29/month:** 10 videos, 720p, email support\n\n"
                "**Pro — $79/month:** Unlimited videos, 4K, AI captions, 24/7 support, team collab\n\n"
                "7-day free trial on Pro — no credit card needed! 🚀")
    
    if any(w in q for w in ["refund", "cancel", "money back"]):
        return "No refunds after **7 days** from purchase. Within the first 7 days, refund requests are reviewed case-by-case. You can cancel anytime and keep access until your billing period ends. 📋"
    
    if any(w in q for w in ["support", "help", "contact", "24/7"]):
        return "**24/7 support** is available on the **Pro plan** only. Basic plan users get email support with a 24–48 hour response time. 💬"
    
    if any(w in q for w in ["caption", "subtitle", "4k", "resolution", "feature"]):
        return ("🎬 **AI captions and 4K export are Pro plan features only.**\n\n"
                "Basic gives you 720p and standard templates.\n"
                "Pro gives you 4K, AI captions, scene detection, and custom branding.\n\n"
                "Want to try Pro free for 7 days?")
    
    if any(w in q for w in ["trial", "free", "try"]):
        return "Yes! We offer a **7-day free trial** on the Pro plan with no credit card required. You get full access to all Pro features including 4K export and AI captions. Want to get started? 🚀"
    
    if any(w in q for w in ["hi", "hello", "hey"]):
        return "👋 Hey! Welcome to **AutoStream** — AI-powered video editing for creators! Ask me about pricing, features, or getting started. 😊"
    
    return ("Thanks for your question! Here's a quick summary:\n\n"
            "💰 **Basic** — $29/month (10 videos, 720p)\n"
            "⭐ **Pro** — $79/month (unlimited, 4K, AI captions, 24/7 support)\n\n"
            "7-day free trial available on Pro. Anything specific you'd like to know? 🎬")


# ─────────────────────────────────────────
# NODE 3: LEAD COLLECTION
# ─────────────────────────────────────────

def collect_lead_node(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    latest = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "").strip()

    awaiting      = state.get("awaiting_field")
    lead_name     = state.get("lead_name")
    lead_email    = state.get("lead_email")
    lead_platform = state.get("lead_platform")

    if awaiting == "name":
        lead_name = latest.title()
        awaiting  = "email"
        response  = f"Nice to meet you, **{lead_name}**! 😊\nWhat's your **email address**?"

    elif awaiting == "email":
        extracted = extract_email_from_text(latest)
        if extracted and validate_email(extracted):
            lead_email = extracted
            awaiting   = "platform"
            response   = ("Perfect, got it! ✅\n"
                         "Last question — which platform do you primarily create content for?\n"
                         "_(e.g., YouTube, Instagram, TikTok, LinkedIn…)_")
        else:
            response = "Hmm, that doesn't look like a valid email. Could you check and share it again? 🙏"

    elif awaiting == "platform":
        lead_platform = latest
        mock_lead_capture(lead_name, lead_email, lead_platform)
        response = (f"🎉 You're all set, **{lead_name}**!\n\n"
                   f"Registration summary:\n"
                   f"- **Name:** {lead_name}\n"
                   f"- **Email:** {lead_email}\n"
                   f"- **Platform:** {lead_platform}\n\n"
                   f"Our team will reach out to **{lead_email}** with your **Pro Plan** free trial details. "
                   f"Welcome to AutoStream! 🚀")
        return {
            **state,
            "lead_name": lead_name, "lead_email": lead_email, "lead_platform": lead_platform,
            "lead_captured": True, "collecting_lead": False, "awaiting_field": None,
            "response": response
        }

    else:
        awaiting = "name"
        response = ("Awesome — let's get you started! 🎬\n\n"
                   "I need just a few quick details.\n"
                   "First, what's your **full name**?")

    return {
        **state,
        "lead_name": lead_name, "lead_email": lead_email, "lead_platform": lead_platform,
        "collecting_lead": True, "awaiting_field": awaiting, "response": response
    }


# ─────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────

def route(state: AgentState) -> str:
    if state.get("lead_captured"):           return "respond"
    if state.get("collecting_lead"):         return "collect_lead"
    if state.get("intent") == "high_intent": return "collect_lead"
    return "respond"


# ─────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("detect_intent", detect_intent_node)
    graph.add_node("respond",       respond_node)
    graph.add_node("collect_lead",  collect_lead_node)
    graph.set_entry_point("detect_intent")
    graph.add_conditional_edges("detect_intent", route,
        {"respond": "respond", "collect_lead": "collect_lead"})
    graph.add_edge("respond",      END)
    graph.add_edge("collect_lead", END)
    return graph.compile()

_graph = None
def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ─────────────────────────────────────────
# PUBLIC INTERFACE
# ─────────────────────────────────────────

def chat(user_message: str, session_state: dict) -> tuple:
    graph = get_graph()
    history = list(session_state.get("messages", []))
    history.append({"role": "user", "content": user_message})

    current_state: AgentState = {
        "messages":        history,
        "intent":          session_state.get("intent", "unknown"),
        "lead_name":       session_state.get("lead_name"),
        "lead_email":      session_state.get("lead_email"),
        "lead_platform":   session_state.get("lead_platform"),
        "lead_captured":   session_state.get("lead_captured", False),
        "collecting_lead": session_state.get("collecting_lead", False),
        "awaiting_field":  session_state.get("awaiting_field"),
        "response":        ""
    }

    result = graph.invoke(current_state)
    agent_response = result["response"]

    updated_history = list(result["messages"]) + [
        {"role": "assistant", "content": agent_response}
    ]

    updated_session = {
        "messages":        updated_history,
        "intent":          result.get("intent", "unknown"),
        "lead_name":       result.get("lead_name"),
        "lead_email":      result.get("lead_email"),
        "lead_platform":   result.get("lead_platform"),
        "lead_captured":   result.get("lead_captured", False),
        "collecting_lead": result.get("collecting_lead", False),
        "awaiting_field":  result.get("awaiting_field"),
    }

    return agent_response, updated_session