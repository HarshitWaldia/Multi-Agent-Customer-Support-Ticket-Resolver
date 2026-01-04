# 🧠 Multi-Agent Customer Support Ticket Resolver  
<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://groq.com/"><img src="https://img.shields.io/badge/Groq-FF6B6B?style=for-the-badge&logo=ai&logoColor=white" alt="Groq"></a>
  <a href="https://www.langchain.com/"><img src="https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=chainlink&logoColor=white" alt="LangChain"></a>
  <a href="https://github.com/langchain-ai/langgraph"><img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=graph&logoColor=white" alt="LangGraph"></a>
  <a href="https://www.gradio.app/"><img src="https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" alt="Gradio"></a>
  <a href="https://python-dotenv.readthedocs.io/"><img src="https://img.shields.io/badge/.ENV-ECD53F?style=for-the-badge&logo=dotenv&logoColor=black" alt="dotenv"></a>
  <img src="https://img.shields.io/badge/AI-Agentic%20System-blueviolet?style=for-the-badge" alt="Agentic AI">
  <img src="https://img.shields.io/badge/Status-Production%20Ready-success?style=for-the-badge" alt="Status">
</p>
**LangGraph + Groq | Production-ready Agentic AI System**

An end-to-end **agentic customer support system** that automatically analyzes, prioritizes, resolves, or escalates customer tickets using **LLM-powered agents** orchestrated via **LangGraph** and **Groq (LLaMA-3 70B)**.

This project demonstrates how **real-world customer support workflows** can be modeled as **collaborating AI agents**, combining deterministic business rules with probabilistic LLM reasoning.

---

## 🚀 Key Features

- ✅ **LLM-powered intent classification** (Groq + LLaMA-3.1-70B)
- ⚡ **Intelligent priority scoring** based on urgency, tier, and impact
- 📚 **Knowledge base retrieval** with auto-resolve logic
- ✍️ **Human-like response generation** with empathy and clarity
- 🚦 **Smart escalation decisions** (rules + LLM judgment)
- 🧩 **LangGraph orchestration** for deterministic agent flow
- 🎨 **Gradio UI** for interactive ticket submission
- 🛡️ Robust **fallback logic** when LLMs fail
- 🧪 Production-ready state management and logging

---

## 🏗️ System Architecture

The system is built as a **multi-agent pipeline**, where each agent is responsible for a single concern and communicates via shared state.

### 🔁 Agent Workflow (LangGraph)

```

Intent Classifier
↓
Priority Scorer
↓
Knowledge Base Search
↓
Response Generator
↓
Escalation Decision

````

Each agent:
- Reads from shared state (`TicketState`)
- Writes structured outputs
- Logs its reasoning for transparency

---

## 🤖 Agents Overview

### 1️⃣ Intent Classifier (LLM)
- Classifies tickets into predefined intents:
  - `password_reset`
  - `billing_inquiry`
  - `refund_request`
  - `feature_request`
  - `technical_issue`
  - `account_cancellation`
  - `shipping_inquiry`
- Returns **intent + confidence + reasoning**
- Falls back to rule-based logic if LLM fails

---

### 2️⃣ Priority Scorer (LLM + Rules)
- Assigns a **priority score (1–10)** and level:
  - Low, Medium, High, Critical
- Considers:
  - Urgency keywords
  - Customer tier
  - Intent severity
  - Business impact
- Ensures high-value or urgent tickets are surfaced

---

### 3️⃣ Knowledge Base Search
- Maps intent → predefined solutions
- Determines:
  - Category
  - Auto-resolvable or not
- Acts as a lightweight **retrieval system (non-RAG)**

---

### 4️⃣ Response Generator (LLM)
- Generates **personalized, empathetic responses**
- Uses:
  - Customer name & tier
  - Intent and KB solution
- Produces production-quality support emails
- Template fallback included

---

### 5️⃣ Escalation Decision Agent (LLM + Hard Rules)
- Decides between:
  - ✅ **Auto-Resolve**
  - 🚨 **Escalate to Human Agent**
- Hard rules override LLM when required:
  - Critical priority
  - Refunds, billing, cancellations
  - Low intent confidence
  - Enterprise / premium customers
- LLM handles nuanced edge cases

---

## 🧾 Ticket State (`TicketState`)

All agents operate on a shared structured state:

```python
class TicketState(TypedDict):
    ticket_text: str
    customer_tier: str
    customer_name: str
    intent: str
    intent_confidence: float
    priority: str
    priority_score: int
    kb_found: bool
    kb_category: str
    kb_solution: str
    response: str
    escalate: bool
    escalation_reason: str
    agent_logs: List[str]
````

This ensures:

* Transparency
* Debuggability
* Deterministic workflows

---

## 🧪 Example Use Cases

* 🔐 “I forgot my password and can’t log in”
* 💳 “URGENT: I was charged twice this month”
* 🐞 “The app crashes when exporting data”
* 💡 “Please add dark mode”
* ❌ “I want to cancel my subscription”
* 🚚 “My order is delayed for 5 days”

---

## 🖥️ User Interface (Gradio)

* Clean, Apple-style UI
* Ticket input with customer tier
* Real-time agent logs
* Final resolution summary
* Auto-generated response preview
* Built-in example tickets

---

## 🛠️ Tech Stack

* **LLM**: Groq (LLaMA-3.1-70B-Versatile)
* **Agent Orchestration**: LangGraph
* **Prompting & Parsing**: LangChain
* **UI**: Gradio
* **State Management**: TypedDict
* **Env Management**: python-dotenv

---

## ⚙️ Setup & Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/HarshitWaldia/Multi-Agent-Customer-Support-Ticket-Resolver
cd Multi-Agent-Customer-Support-Ticket-Resolver
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Set Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4️⃣ Run the App

```bash
python main.py
```

Gradio will launch locally in your browser.

---

## 📈 Why This Project Matters

This project showcases:

* **True agentic AI** (not just a chatbot)
* **LLMs as decision-makers**, not only text generators
* **Hybrid AI systems** (rules + LLMs)
* **Production-oriented architecture**
* **Clear separation of concerns**

It is ideal for:

* AI engineering portfolios
* Agentic AI research
* Customer support automation
* LangGraph learning projects
* Interview demonstrations

---

## 🧭 Future Enhancements

* 🔍 RAG with vector database (FAISS / Pinecone)
* 🗂️ Ticket persistence (DB integration)
* 📊 Analytics dashboard
* 🧠 Memory per customer
* 🔐 Role-based escalation workflows
* 🌐 API deployment (FastAPI)

---

## 👤 Author

**Harshit Waldia**

Agentic AI • LangGraph • LLM Systems

---

✨ Built to demonstrate how modern Agentic AI systems should actually work in production.

