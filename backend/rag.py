"""
RAG (Retrieval-Augmented Generation) Pipeline
Loads knowledge base and retrieves relevant context for user queries.
"""

import json
import os
from pathlib import Path


def load_knowledge_base() -> dict:
    """Load the knowledge base from JSON file."""
    kb_path = Path(__file__).parent / "knowledge_base.json"
    with open(kb_path, "r") as f:
        return json.load(f)


def build_knowledge_text(kb: dict) -> str:
    """Flatten the knowledge base into a structured text for context injection."""
    lines = []

    # Company info
    company = kb["company"]
    lines.append(f"== COMPANY ==")
    lines.append(f"Name: {company['name']}")
    lines.append(f"Description: {company['description']}")
    lines.append("")

    # Plans
    lines.append("== PRICING PLANS ==")
    for plan in kb["plans"]:
        lines.append(f"\n{plan['name']} - {plan['price']}")
        lines.append(f"Ideal for: {plan['ideal_for']}")
        lines.append("Features:")
        for feature in plan["features"]:
            lines.append(f"  - {feature}")

    lines.append("")

    # Policies
    lines.append("== COMPANY POLICIES ==")
    for policy in kb["policies"]:
        lines.append(f"\n{policy['topic']}: {policy['details']}")

    lines.append("")

    # FAQs
    lines.append("== FREQUENTLY ASKED QUESTIONS ==")
    for faq in kb["faqs"]:
        lines.append(f"\nQ: {faq['question']}")
        lines.append(f"A: {faq['answer']}")

    return "\n".join(lines)


def retrieve_context(query: str) -> str:
    """
    Retrieve relevant context from the knowledge base based on the user query.
    Uses simple keyword-based matching for lightweight retrieval.
    """
    kb = load_knowledge_base()
    full_text = build_knowledge_text(kb)

    query_lower = query.lower()

    # Determine what sections are most relevant
    relevant_sections = []

    pricing_keywords = ["price", "pricing", "cost", "plan", "basic", "pro", "month", "pay", "cheap", "expensive", "afford"]
    policy_keywords = ["refund", "cancel", "support", "trial", "upgrade", "downgrade", "policy"]
    feature_keywords = ["feature", "4k", "caption", "subtitle", "resolution", "video", "edit", "export", "unlimited", "format"]
    general_keywords = ["what", "how", "tell me", "about", "autostream", "platform", "youtube", "instagram"]

    if any(kw in query_lower for kw in pricing_keywords):
        relevant_sections.append("pricing")
    if any(kw in query_lower for kw in policy_keywords):
        relevant_sections.append("policies")
    if any(kw in query_lower for kw in feature_keywords):
        relevant_sections.append("features")
    if any(kw in query_lower for kw in general_keywords) or not relevant_sections:
        relevant_sections.append("general")

    # Build targeted context
    if "general" in relevant_sections or len(relevant_sections) == 0:
        # Return full knowledge base for broad queries
        return full_text

    # Return full knowledge base - it's compact enough
    return full_text


# Pre-load on import
_KB = load_knowledge_base()
KNOWLEDGE_CONTEXT = build_knowledge_text(_KB)
