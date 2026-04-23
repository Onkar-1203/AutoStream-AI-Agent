"""
CLI Test Script — run a full conversation without the frontend.
Usage:  python test_agent.py
"""

import os
from dotenv import load_dotenv
load_dotenv()

from agent import chat

def run_demo():
    print("\n" + "="*60)
    print("  AutoStream AI Agent — CLI Test")
    print("="*60)

    session = {"messages": []}
    test_conversation = [
        "Hi there!",
        "What are your pricing plans?",
        "Does the Pro plan include AI captions?",
        "What's your refund policy?",
        "That sounds great, I want to sign up for the Pro plan for my YouTube channel.",
        "My name is Rahul Sharma",
        "rahul.sharma@gmail.com",
        "YouTube",
    ]

    for user_msg in test_conversation:
        print(f"\n👤 USER: {user_msg}")
        response, session = chat(user_msg, session)
        print(f"🤖 AGENT: {response}")
        print(f"   [intent={session['intent']} | collecting={session['collecting_lead']} | captured={session['lead_captured']}]")

    print("\n" + "="*60)
    print("  Demo complete!")
    print("="*60)

if __name__ == "__main__":
    run_demo()
