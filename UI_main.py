"""
Multi-Agent Customer Support Ticket Resolver using LangGraph + Groq
Production-ready agentic AI system with LLM-powered intent classification
"""

import gradio as gr
import time
import json
import re
import os
from typing import TypedDict, List, Dict, Any
from dataclasses import dataclass
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# STATE DEFINITION 
class TicketState(TypedDict):
    """Shared state across all agents"""

    ticket_text: str
    customer_tier: str
    customer_name: str
    intent: str
    intent_confidence: float
    intent_reasoning: str
    priority: str
    priority_score: int
    priority_reasoning: str
    kb_found: bool
    kb_category: str
    kb_solution: str
    response: str
    escalate: bool
    escalation_reason: str
    agent_logs: List[str]


# KNOWLEDGE BASE
KNOWLEDGE_BASE = {
    "password_reset": {
        "solution": 'To reset your password: 1) Go to the login page, 2) Click "Forgot Password", 3) Enter your email, 4) Check your inbox for a reset link (check spam folder), 5) Create a new strong password with at least 8 characters including numbers and symbols.',
        "category": "Account Access",
        "auto_resolve": True,
    },
    "billing_inquiry": {
        "solution": "You can view your billing history in Account Settings > Billing & Payments. For payment method updates, go to Payment Methods. All charges are processed securely and itemized. Download invoices directly from your billing dashboard.",
        "category": "Billing",
        "auto_resolve": False,  # Usually needs human review
    },
    "refund_request": {
        "solution": "Refund requests are processed within 5-7 business days. Please provide your order number and reason for the refund. Refunds are issued to the original payment method. You can track refund status in your account dashboard.",
        "category": "Refunds",
        "auto_resolve": False,  # Requires approval
    },
    "feature_request": {
        "solution": "Thank you for your feedback! Feature requests are reviewed by our product team quarterly. You can track popular requests and vote for features in our community forum at community.example.com/features.",
        "category": "Product Feedback",
        "auto_resolve": True,
    },
    "technical_issue": {
        "solution": "For technical issues, please try: 1) Clear your browser cache and cookies, 2) Update to the latest browser version, 3) Disable browser extensions temporarily, 4) Check our status page at status.example.com for ongoing incidents, 5) Try accessing from an incognito window.",
        "category": "Technical Support",
        "auto_resolve": False,  # May need debugging
    },
    "account_cancellation": {
        "solution": 'To cancel your account: 1) Go to Settings > Account, 2) Click "Cancel Subscription", 3) Provide feedback (optional), 4) Confirm cancellation. Your data will be retained for 30 days. You can reactivate anytime during this period.',
        "category": "Account Management",
        "auto_resolve": False,  # Retention opportunity
    },
    "shipping_inquiry": {
        "solution": "Track your shipment using the tracking number in your order confirmation email. Standard shipping takes 5-7 business days, expedited takes 2-3 days. For shipping issues, contact carrier directly or reach out to our support team.",
        "category": "Orders & Shipping",
        "auto_resolve": True,
    },
}

# LLM INITIALIZATION 
llm = ChatGroq(
    model="llama-3.1-70b-versatile",  # More capable model for intent classification
    temperature=0.2,
    groq_api_key=GROQ_API_KEY,
)


# AGENT 1: INTENT CLASSIFIER (LLM-POWERED) 
def intent_classifier_agent(state: TicketState) -> TicketState:
    """
    LLM-powered intent classification with predefined categories
    Uses Groq for fast, accurate intent detection
    """
    state["agent_logs"].append(
        "🎯 Intent Classifier: Analyzing customer query with LLM..."
    )

    # Define intent categories
    intent_categories = list(KNOWLEDGE_BASE.keys())

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert customer support intent classifier. Analyze the customer's support ticket and classify it into ONE of these predefined categories:

**Available Intent Categories:**
{intent_categories}

**Category Descriptions:**
- password_reset: Customer can't access account, forgot password, login issues
- billing_inquiry: Questions about charges, invoices, payment methods, billing history
- refund_request: Customer wants money back, cancel order, dissatisfied with product
- feature_request: Suggestions for new features, product improvements, enhancements
- technical_issue: Bugs, errors, system not working, performance problems
- account_cancellation: Want to close account, cancel subscription, delete account
- shipping_inquiry: Order tracking, delivery questions, shipping delays

**Customer Ticket:**
"{ticket_text}"

**Customer Tier:** {customer_tier}

**Your Task:**
Analyze the ticket and return ONLY a valid JSON object with this exact structure:
{{
    "intent": "one_of_the_predefined_categories",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why this intent was chosen"
}}

**Rules:**
1. Intent MUST be one of: {intent_categories}
2. Confidence should be 0.0 to 1.0
3. If unclear or multiple intents, choose the PRIMARY intent
4. If none fit well, use "technical_issue" as fallback
5. Return ONLY the JSON, no extra text
"""
    )

    chain = prompt | llm | StrOutputParser()

    try:
        result = chain.invoke(
            {
                "ticket_text": state["ticket_text"],
                "customer_tier": state["customer_tier"],
                "intent_categories": ", ".join(intent_categories),
            }
        )

        # Parse LLM response
        result = result.strip()
        if "```json" in result:
            result = result.split("```json")[1].split("```")[0].strip()
        elif "```" in result:
            result = result.split("```")[1].split("```")[0].strip()

        # Extract JSON using regex if needed
        json_match = re.search(r"\{.*\}", result, re.DOTALL)
        if json_match:
            result = json_match.group(0)

        parsed = json.loads(result)

        # Validate intent is in predefined list
        intent = parsed.get("intent", "technical_issue")
        if intent not in intent_categories:
            intent = "technical_issue"
            parsed["confidence"] = 0.6
            parsed["reasoning"] = "Fallback to technical_issue - unclear intent"

        state["intent"] = intent
        state["intent_confidence"] = float(parsed.get("confidence", 0.8))
        state["intent_reasoning"] = parsed.get("reasoning", "Classified by LLM")

        state["agent_logs"].append(
            f"   ✓ Intent: **{intent.replace('_', ' ').title()}** "
            f"({state['intent_confidence']:.0%} confidence)"
        )

    except Exception as e:
        # Fallback to rule-based
        state["agent_logs"].append(
            f"   ⚠️ LLM classification failed, using rule-based fallback"
        )
        state = fallback_intent_classification(state)

    return state


def fallback_intent_classification(state: TicketState) -> TicketState:
    """Fallback rule-based intent classification"""
    text_lower = state["ticket_text"].lower()

    if "password" in text_lower or "login" in text_lower or "access" in text_lower:
        state["intent"] = "password_reset"
        state["intent_confidence"] = 0.90
    elif (
        "bill" in text_lower
        or "charge" in text_lower
        or "payment" in text_lower
        or "invoice" in text_lower
    ):
        state["intent"] = "billing_inquiry"
        state["intent_confidence"] = 0.85
    elif (
        "refund" in text_lower
        or "money back" in text_lower
        or "cancel order" in text_lower
    ):
        state["intent"] = "refund_request"
        state["intent_confidence"] = 0.88
    elif (
        "feature" in text_lower
        or "suggestion" in text_lower
        or "improve" in text_lower
        or "add" in text_lower
    ):
        state["intent"] = "feature_request"
        state["intent_confidence"] = 0.82
    elif (
        "cancel" in text_lower
        or "close account" in text_lower
        or "delete account" in text_lower
    ):
        state["intent"] = "account_cancellation"
        state["intent_confidence"] = 0.87
    elif (
        "track" in text_lower
        or "shipping" in text_lower
        or "delivery" in text_lower
        or "order" in text_lower
    ):
        state["intent"] = "shipping_inquiry"
        state["intent_confidence"] = 0.84
    else:
        state["intent"] = "technical_issue"
        state["intent_confidence"] = 0.75

    state["intent_reasoning"] = "Rule-based classification"
    return state


# AGENT 2: PRIORITY SCORER (LLM-ENHANCED) 
def priority_scorer_agent(state: TicketState) -> TicketState:
    """
    LLM-enhanced priority scoring with business rules
    """
    state["agent_logs"].append("⚡ Priority Scorer: Evaluating ticket urgency...")

    prompt = ChatPromptTemplate.from_template(
        """
You are a customer support priority assessment expert.

**Ticket Information:**
- Text: "{ticket_text}"
- Intent: {intent}
- Customer Tier: {customer_tier}

**Your Task:**
Assess the urgency and assign a priority score (1-10) based on:
1. Urgency keywords (urgent, asap, critical, emergency, immediately, losing money)
2. Customer tier importance (enterprise > premium > standard > free)
3. Intent severity (billing/refund > technical > account access > feature request)
4. Business impact (revenue loss, service disruption, security)

Return ONLY valid JSON:
{{
    "priority_score": 7,
    "priority_level": "high",
    "reasoning": "Contains urgency keywords and affects billing"
}}

Priority levels: critical (8-10), high (6-7), medium (4-5), low (1-3)
"""
    )

    chain = prompt | llm | StrOutputParser()

    try:
        result = chain.invoke(
            {
                "ticket_text": state["ticket_text"],
                "intent": state["intent"],
                "customer_tier": state["customer_tier"],
            }
        )

        # Parse response
        result = result.strip()
        if "```json" in result:
            result = result.split("```json")[1].split("```")[0].strip()

        json_match = re.search(r"\{.*\}", result, re.DOTALL)
        if json_match:
            result = json_match.group(0)

        parsed = json.loads(result)

        state["priority_score"] = int(parsed.get("priority_score", 5))
        state["priority"] = parsed.get("priority_level", "medium")
        state["priority_reasoning"] = parsed.get("reasoning", "LLM-assessed priority")

    except Exception as e:
        # Fallback to rule-based
        state = fallback_priority_scoring(state)

    state["agent_logs"].append(
        f"   ✓ Priority: **{state['priority'].upper()}** (score: {state['priority_score']}/10)"
    )

    return state


def fallback_priority_scoring(state: TicketState) -> TicketState:
    """Rule-based priority scoring fallback"""
    urgent_keywords = [
        "urgent",
        "asap",
        "immediately",
        "critical",
        "emergency",
        "cant access",
        "losing money",
        "down",
        "broken",
    ]
    text_lower = state["ticket_text"].lower()
    is_urgent = any(keyword in text_lower for keyword in urgent_keywords)

    score = 3  # base score

    # Intent-based scoring
    if state["intent"] in ["refund_request", "billing_inquiry", "account_cancellation"]:
        score += 3
    elif state["intent"] == "technical_issue":
        score += 2
    elif state["intent"] == "password_reset":
        score += 2

    # Tier-based scoring
    tier_scores = {"enterprise": 3, "premium": 2, "standard": 1, "free": 0}
    score += tier_scores.get(state["customer_tier"], 0)

    # Urgency keywords
    if is_urgent:
        score += 3

    # Determine priority level
    if score >= 8:
        state["priority"] = "critical"
    elif score >= 6:
        state["priority"] = "high"
    elif score >= 4:
        state["priority"] = "medium"
    else:
        state["priority"] = "low"

    state["priority_score"] = min(score, 10)
    state["priority_reasoning"] = (
        f"Rule-based: urgency={is_urgent}, tier={state['customer_tier']}, intent={state['intent']}"
    )

    return state


# AGENT 3: KNOWLEDGE BASE SEARCH 
def kb_search_agent(state: TicketState) -> TicketState:
    """Retrieves relevant solutions from knowledge base"""
    state["agent_logs"].append("📚 KB Search: Retrieving solutions...")

    kb_entry = KNOWLEDGE_BASE.get(state["intent"])

    if kb_entry:
        state["kb_found"] = True
        state["kb_category"] = kb_entry["category"]
        state["kb_solution"] = kb_entry["solution"]
        state["agent_logs"].append(f"   ✓ Found: {kb_entry['category']}")
    else:
        state["kb_found"] = False
        state["kb_category"] = "General"
        state["kb_solution"] = ""
        state["agent_logs"].append("   ⚠️ No KB match found")

    return state


# AGENT 4: RESPONSE GENERATOR (LLM-POWERED) 
def response_generator_agent(state: TicketState) -> TicketState:
    """
    Generates personalized, empathetic customer responses using LLM
    """
    state["agent_logs"].append("✍️ Response Generator: Crafting customer reply...")

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert customer support agent writing a response to a customer.

**Customer Information:**
- Name: {customer_name}
- Tier: {customer_tier}
- Ticket: "{ticket_text}"

**Context:**
- Intent: {intent}
- Category: {kb_category}
- Solution Available: {kb_found}

{kb_solution_section}

**Your Task:**
Write a professional, empathetic customer support response that:
1. Addresses the customer by name
2. Acknowledges their concern specifically
3. Provides the solution clearly (if available)
4. Maintains a helpful, positive tone
5. Offers next steps or additional help

**Guidelines:**
- Be concise but thorough
- Use bullet points for multi-step solutions
- Show empathy for their frustration
- End with a clear call-to-action or closing

Write the complete email response:
"""
    )

    kb_solution_section = ""
    if state["kb_found"]:
        kb_solution_section = f"""**Available Solution:**
{state['kb_solution']}

Use this information to help the customer."""
    else:
        kb_solution_section = "**No direct solution available.** Inform customer that a specialist will review their case."

    chain = prompt | llm | StrOutputParser()

    try:
        response = chain.invoke(
            {
                "customer_name": state["customer_name"],
                "customer_tier": state["customer_tier"],
                "ticket_text": state["ticket_text"],
                "intent": state["intent"].replace("_", " ").title(),
                "kb_category": state["kb_category"],
                "kb_found": "Yes" if state["kb_found"] else "No",
                "kb_solution_section": kb_solution_section,
            }
        )

        state["response"] = response.strip()
        state["agent_logs"].append("   ✓ Response generated successfully")

    except Exception as e:
        # Fallback template
        state["response"] = generate_fallback_response(state)
        state["agent_logs"].append("   ⚠️ Used template response")

    return state


def generate_fallback_response(state: TicketState) -> str:
    """Template-based response fallback"""
    if not state["kb_found"]:
        return f"""Dear {state['customer_name']},

Thank you for contacting us. We've received your inquiry regarding {state['kb_category'].lower()}.

Our support team will review your case and respond within 24 hours. We appreciate your patience.

Best regards,
Customer Support Team"""

    return f"""Dear {state['customer_name']},

Thank you for reaching out regarding {state['kb_category'].lower()}.

{state['kb_solution']}

If you need further assistance, please don't hesitate to reach out.

Best regards,
Customer Support Team"""


# AGENT 5: ESCALATION DECISION (LLM-ENHANCED) 
def escalation_decision_agent(state: TicketState) -> TicketState:
    """
    LLM-enhanced escalation decision with business rules
    """
    state["agent_logs"].append("🚦 Escalation Agent: Evaluating routing...")

    # Get KB auto-resolve flag
    kb_entry = KNOWLEDGE_BASE.get(state["intent"], {})
    kb_auto_resolve = kb_entry.get("auto_resolve", False)

    # Business rules (hard constraints)
    hard_escalation_reasons = []

    if state["priority"] == "critical":
        hard_escalation_reasons.append("Critical priority requires human review")

    if state["intent"] in ["refund_request", "account_cancellation", "billing_inquiry"]:
        hard_escalation_reasons.append(
            f"{state['intent'].replace('_', ' ').title()} requires approval"
        )

    if not state["kb_found"]:
        hard_escalation_reasons.append("No knowledge base solution available")

    if state["intent_confidence"] < 0.75:
        hard_escalation_reasons.append(
            f"Low intent confidence ({state['intent_confidence']:.0%})"
        )

    if state["customer_tier"] in ["enterprise", "premium"] and state["priority"] in [
        "high",
        "critical",
    ]:
        hard_escalation_reasons.append("High-value customer with urgent issue")

    # If hard rules triggered, escalate immediately
    if hard_escalation_reasons:
        state["escalate"] = True
        state["escalation_reason"] = " | ".join(hard_escalation_reasons)
        state["agent_logs"].append(
            f"   ✓ Decision: **ESCALATE** - {state['escalation_reason']}"
        )
        return state

    # Otherwise, use LLM for nuanced decision
    prompt = ChatPromptTemplate.from_template(
        """
You are an escalation decision expert for customer support.

**Ticket Context:**
- Intent: {intent} (confidence: {intent_confidence})
- Priority: {priority} (score: {priority_score}/10)
- KB Solution Available: {kb_found}
- Can Auto-Resolve: {kb_auto_resolve}
- Customer Tier: {customer_tier}
- Original Ticket: "{ticket_text}"

**Your Task:**
Decide if this ticket should be:
1. AUTO-RESOLVED (AI handles it completely)
2. ESCALATED (needs human agent)

**Escalation Criteria:**
- Complex issues requiring human judgment
- Edge cases not covered by KB
- Emotional/sensitive situations
- Potential legal/compliance issues
- Ambiguous or multi-intent requests

Return ONLY valid JSON:
{{
    "should_escalate": false,
    "confidence": 0.85,
    "reasoning": "Simple password reset with clear KB solution"
}}
"""
    )

    chain = prompt | llm | StrOutputParser()

    try:
        result = chain.invoke(
            {
                "intent": state["intent"],
                "intent_confidence": f"{state['intent_confidence']:.0%}",
                "priority": state["priority"],
                "priority_score": state["priority_score"],
                "kb_found": "Yes" if state["kb_found"] else "No",
                "kb_auto_resolve": "Yes" if kb_auto_resolve else "No",
                "customer_tier": state["customer_tier"],
                "ticket_text": state["ticket_text"],
            }
        )

        # Parse response
        result = result.strip()
        if "```json" in result:
            result = result.split("```json")[1].split("```")[0].strip()

        json_match = re.search(r"\{.*\}", result, re.DOTALL)
        if json_match:
            result = json_match.group(0)

        parsed = json.loads(result)

        state["escalate"] = parsed.get("should_escalate", False)
        state["escalation_reason"] = parsed.get("reasoning", "LLM decision")

    except Exception as e:
        # Fallback: auto-resolve if KB solution and not sensitive
        state["escalate"] = not (state["kb_found"] and kb_auto_resolve)
        state["escalation_reason"] = "Fallback decision based on KB availability"

    decision = "ESCALATE" if state["escalate"] else "AUTO-RESOLVE"
    state["agent_logs"].append(
        f"   ✓ Decision: **{decision}** - {state['escalation_reason']}"
    )

    return state


# LANGGRAPH WORKFLOW 
def create_support_graph():
    """Creates the LangGraph workflow"""

    workflow = StateGraph(TicketState)

    # Add agent nodes
    workflow.add_node("intent_classifier", intent_classifier_agent)
    workflow.add_node("priority_scorer", priority_scorer_agent)
    workflow.add_node("kb_search", kb_search_agent)
    workflow.add_node("response_generator", response_generator_agent)
    workflow.add_node("escalation_decision", escalation_decision_agent)

    # Define flow
    workflow.set_entry_point("intent_classifier")
    workflow.add_edge("intent_classifier", "priority_scorer")
    workflow.add_edge("priority_scorer", "kb_search")
    workflow.add_edge("kb_search", "response_generator")
    workflow.add_edge("response_generator", "escalation_decision")
    workflow.add_edge("escalation_decision", END)

    return workflow.compile()


# MAIN PROCESSING FUNCTION 
def process_ticket(ticket_text: str, customer_tier: str, customer_name: str):
    """Main orchestration function"""
    if not ticket_text.strip():
        return "⚠️ Please enter a ticket description", ""

    if not GROQ_API_KEY:
        return "❌ Error: GROQ_API_KEY not found. Please set it in .env file", ""

    # Initialize state
    initial_state = {
        "ticket_text": ticket_text,
        "customer_tier": customer_tier,
        "customer_name": customer_name or "Valued Customer",
        "intent": "",
        "intent_confidence": 0.0,
        "intent_reasoning": "",
        "priority": "low",
        "priority_score": 0,
        "priority_reasoning": "",
        "kb_found": False,
        "kb_category": "",
        "kb_solution": "",
        "response": "",
        "escalate": False,
        "escalation_reason": "",
        "agent_logs": [],
    }

    # Create and run graph
    try:
        graph = create_support_graph()

        # Show progress
        yield "🔄 Initializing agents...", ""
        time.sleep(0.3)

        # Run workflow
        result = graph.invoke(initial_state)

        # Format output
        logs = format_logs(result["agent_logs"])
        output = format_result(result)

        yield logs, output

    except Exception as e:
        error_msg = (
            f"❌ **Error:** {str(e)}\n\nPlease check your GROQ_API_KEY and try again."
        )
        yield error_msg, ""


def format_logs(logs: List[str]) -> str:
    """Formats agent activity logs"""
    return "\n".join(logs)


def format_result(state: Dict) -> str:
    """Formats final resolution output"""
    priority_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}

    result = f"""
## 📊 Resolution Summary

### Status
{"🚨 **ESCALATE TO HUMAN AGENT**" if state["escalate"] else "✅ **AUTO-RESOLVED**"}

### Classification
- **Intent**: {state['intent'].replace('_', ' ').title()} ({state['intent_confidence']:.0%} confidence)
- **Category**: {state['kb_category']}
- **Priority**: {priority_emoji.get(state['priority'], '⚪')} {state['priority'].upper()} (score: {state['priority_score']}/10)

### Reasoning
**Intent**: {state['intent_reasoning']}
**Priority**: {state['priority_reasoning']}
**Escalation**: {state['escalation_reason']}

---

## ✉️ Generated Response

{state['response']}
"""
    return result


# GRADIO UI 
def create_ui():
    """Creates minimal Apple-style Gradio interface"""

    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="slate", neutral_hue="slate"),
        css="""
        .title { text-align: center; font-size: 3em; font-weight: 300; 
                margin-bottom: 0.2em; color: #1f2937; }
        .subtitle { text-align: center; font-size: 1.1em; font-weight: 300; 
                   color: #6b7280; margin-bottom: 2em; }
        """,
    ) as demo:

        gr.HTML('<div class="title">Support AI</div>')
        gr.HTML('<div class="subtitle">LangGraph + Groq Multi-Agent System</div>')

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Submit Ticket")

                customer_name = gr.Textbox(
                    label="Customer Name", placeholder="John Doe", value="John Doe"
                )

                customer_tier = gr.Radio(
                    choices=["free", "standard", "premium", "enterprise"],
                    value="standard",
                    label="Customer Tier",
                )

                ticket_input = gr.Textbox(
                    lines=6,
                    placeholder="Describe your issue in detail...",
                    label="Support Ticket",
                )

                submit_btn = gr.Button(
                    "🚀 Process Ticket", variant="primary", size="lg"
                )

                gr.Markdown("### 🤖 Agent Activity")
                agent_logs = gr.Markdown(value="_Waiting for ticket..._")

            with gr.Column(scale=1):
                gr.Markdown("### 📋 Resolution Output")
                result_output = gr.Markdown(value="_Submit a ticket to see results_")

        # Event handler
        submit_btn.click(
            fn=process_ticket,
            inputs=[ticket_input, customer_tier, customer_name],
            outputs=[agent_logs, result_output],
        )

        # Examples
        gr.Markdown("---")
        gr.Markdown("### 💡 Example Tickets")
        gr.Examples(
            examples=[
                [
                    "I forgot my password and can't access my account. Please help!",
                    "standard",
                    "Harshit Waldia",
                ],
                [
                    "URGENT: I was charged $299 twice this month! Need immediate refund!",
                    "premium",
                    "Ayush Singh",
                ],
                [
                    "Your app crashes every time I try to export data as CSV. This is critical for my business.",
                    "enterprise",
                    "Rahul Sharma",
                ],
                [
                    "Can you add a dark mode? It would really help with eye strain.",
                    "free",
                    "Diwas Acharya",
                ],
                [
                    "I want to cancel my subscription. Not satisfied with the service.",
                    "standard",
                    "Sneha Gupta",
                ],
                [
                    "Where is my order? Tracking shows it's stuck for 5 days!",
                    "premium",
                    "Cristiano Ronaldo",
                ],
            ],
            inputs=[ticket_input, customer_tier, customer_name],
        )

        gr.Markdown(
            """
---
### 🔧 System Architecture
This system uses **6 specialized agents** orchestrated by LangGraph:
1. **Intent Classifier** (LLM) - Groq-powered intent detection
2. **Priority Scorer** (LLM) - Intelligent urgency assessment  
3. **KB Search** (Retrieval) - Solution lookup
4. **Response Generator** (LLM) - Personalized responses
5. **Escalation Decision** (LLM + Rules) - Smart routing

**Tech Stack:** LangGraph • Groq • LangChain • Gradio
        """
        )

    return demo


# MAIN 
if __name__ == "__main__":
    demo = create_ui()
    demo.launch()
