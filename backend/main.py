"""
FastAPI Backend Server for AutoStream Agent
"""

import os
import uuid
import traceback
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from agent import chat

app = FastAPI(
    title="AutoStream AI Agent API",
    description="Conversational AI agent for AutoStream SaaS product.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions: dict = {}


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str

class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    lead_captured: bool
    collecting_lead: bool
    awaiting_field: Optional[str]
    lead_info: Optional[dict]


@app.get("/")
def root():
    return {"status": "AutoStream Agent API is running 🚀"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/debug")
def debug():
    """Debug endpoint - shows env and import status"""
    key = os.getenv("GEMINI_API_KEY")
    return {
        "gemini_key_set": key is not None,
        "gemini_key_prefix": key[:8] + "..." if key and len(key) > 8 else "NOT SET",
        "gemini_key_length": len(key) if key else 0,
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    session_state = sessions.get(session_id, {"messages": []})

    try:
        response_text, updated_state = chat(request.message, session_state)
    except Exception as e:
        # Print full traceback to terminal so we can see it
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")

    sessions[session_id] = updated_state

    lead_info = None
    if updated_state.get("lead_captured"):
        lead_info = {
            "name": updated_state.get("lead_name"),
            "email": updated_state.get("lead_email"),
            "platform": updated_state.get("lead_platform"),
        }

    return ChatResponse(
        session_id=session_id,
        response=response_text,
        intent=updated_state.get("intent", "unknown"),
        lead_captured=updated_state.get("lead_captured", False),
        collecting_lead=updated_state.get("collecting_lead", False),
        awaiting_field=updated_state.get("awaiting_field"),
        lead_info=lead_info
    )

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "session cleared"}