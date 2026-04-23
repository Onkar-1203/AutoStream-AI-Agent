# AutoStream AI Agent 🎬

A **Social-to-Lead Agentic Workflow** built for ServiceHive's Inflx platform assignment.

AutoStream's conversational AI agent handles product inquiries, identifies high-intent users, and captures qualified leads — end to end.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Frontend (HTML/JS)                │
│         Chat UI → REST API calls to FastAPI          │
└────────────────────────┬────────────────────────────┘
                         │ HTTP POST /chat
┌────────────────────────▼────────────────────────────┐
│                FastAPI Backend (main.py)             │
│         Session management · Request routing         │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│              LangGraph Agent (agent.py)              │
│                                                      │
│  ┌──────────────┐   ┌──────────────┐                │
│  │ detect_intent│──▶│   respond    │ (RAG-powered)  │
│  │    (node)    │   │    (node)    │                │
│  └──────────────┘   └──────────────┘                │
│         │                                            │
│         ▼                                            │
│  ┌──────────────┐                                   │
│  │ collect_lead │ (tool execution node)              │
│  │    (node)    │                                   │
│  └──────────────┘                                   │
└────────────────────────┬────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        │                                 │
┌───────▼──────┐                ┌─────────▼────────┐
│   RAG Layer  │                │   Tools Layer    │
│  (rag.py)    │                │  (tools.py)      │
│              │                │                  │
│ knowledge_   │                │ mock_lead_       │
│ base.json    │                │ capture()        │
└──────────────┘                └──────────────────┘
```

### Why LangGraph?

LangGraph was chosen over AutoGen for this project because:

1. **Explicit state machine** — LangGraph defines nodes and edges clearly, making the flow of `detect_intent → respond / collect_lead` auditable and easy to extend.
2. **Typed state management** — The `AgentState` TypedDict carries conversation history, detected intent, and lead collection fields across all turns without any global variables.
3. **Conditional routing** — LangGraph's `add_conditional_edges` allows dynamic routing based on state (e.g., routing to `collect_lead` only when `high_intent` is detected), which is exactly what this use case requires.
4. **Memory across turns** — The full `messages` list is persisted in state and passed to the LLM each turn, giving the agent 5–6 turn memory out of the box.

### State Management

State is managed via a `AgentState` TypedDict passed through the LangGraph pipeline:

| Field | Purpose |
|---|---|
| `messages` | Full conversation history (user + assistant turns) |
| `intent` | Latest detected intent: greeting / inquiry / high_intent |
| `collecting_lead` | True when mid-collection of lead info |
| `awaiting_field` | Which field is next: name / email / platform |
| `lead_name/email/platform` | Progressively filled as user provides info |
| `lead_captured` | True after `mock_lead_capture()` is called |

---

## 🚀 How to Run Locally

### Prerequisites

- Python 3.9+
- A **Gemini API key** (free at [aistudio.google.com](https://aistudio.google.com))

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent

pip install -r requirements.txt
```

### 2. Set Your API Key

```bash
cd backend
cp .env.example .env
# Edit .env and add your Gemini API key:
# GEMINI_API_KEY=your_key_here
```

### 3. Start the Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

The API will be live at `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

### 4. Open the Frontend

Simply open `frontend/index.html` in your browser.

> No build step needed — it's a single HTML file.

---

## 📱 WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, the following integration approach would be used:

### Architecture

```
WhatsApp User
      │
      ▼
WhatsApp Business API (Meta Cloud API)
      │  Webhook POST (message received)
      ▼
Webhook Handler (FastAPI endpoint: /webhook)
      │  Extracts sender phone + message text
      ▼
AutoStream Agent (same LangGraph agent)
      │  Returns response text
      ▼
WhatsApp Business API  ──▶  Send reply to user
```

### Step-by-Step Integration

1. **Register a WhatsApp Business Account** via Meta Developer Portal and obtain a `WHATSAPP_TOKEN` and `PHONE_NUMBER_ID`.

2. **Add a `/webhook` endpoint** to FastAPI:

```python
@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    data = await request.json()
    # Extract sender phone and message
    phone = data["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
    text  = data["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]
    
    # Use phone number as session ID for per-user memory
    session = sessions.get(phone, {"messages": []})
    response_text, updated_session = chat(text, session)
    sessions[phone] = updated_session
    
    # Send reply via WhatsApp Cloud API
    requests.post(
        f"https://graph.facebook.com/v18.0/{PHONE_NUMBER_ID}/messages",
        headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
        json={"messaging_product": "whatsapp", "to": phone,
              "type": "text", "text": {"body": response_text}}
    )
    return {"status": "ok"}
```

3. **Expose the server** via ngrok or deploy to a cloud host (Render, Railway, etc.).

4. **Register the webhook URL** in the Meta Developer Portal under WhatsApp → Configuration → Webhook URL.

5. **Phone number = Session ID**: Each WhatsApp user's phone number acts as a unique session key, preserving conversation memory across their turns.

---

## 📁 Project Structure

```
autostream-agent/
├── backend/
│   ├── agent.py           # LangGraph agent (intent detection, RAG, lead capture)
│   ├── rag.py             # RAG pipeline and knowledge retrieval
│   ├── tools.py           # Lead capture tool + validation helpers
│   ├── main.py            # FastAPI server
│   ├── knowledge_base.json # AutoStream product knowledge base
│   └── .env.example       # Environment variable template
├── frontend/
│   └── index.html         # Chat UI (vanilla HTML/CSS/JS)
├── requirements.txt
└── README.md
```

---

## 🎯 Agent Capabilities

| Capability | Implementation |
|---|---|
| Intent Detection | LLM-based classifier (Gemini 1.5 Flash) → greeting / inquiry / high_intent |
| RAG | Local JSON knowledge base → context injected into system prompt |
| Lead Collection | Step-by-step state machine (name → email → platform) |
| Tool Execution | `mock_lead_capture()` called only after all 3 fields collected |
| Memory | Full message history in LangGraph state across 5–6 turns |

---

## 🔑 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Framework | LangGraph + LangChain |
| LLM | Google Gemini 1.5 Flash |
| API Server | FastAPI + Uvicorn |
| Frontend | HTML / CSS / Vanilla JS |
| Knowledge Base | Local JSON |

---

*Built as part of the ServiceHive ML Intern assignment — Social-to-Lead Agentic Workflow.*
