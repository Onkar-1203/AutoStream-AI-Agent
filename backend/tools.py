"""
Tool Execution Module
Handles lead capture tool and any other backend actions.
"""

import re
from datetime import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Mock lead capture function.
    In production this would POST to a CRM like HubSpot, Salesforce, etc.
    """
    print(f"\n{'='*50}")
    print(f"✅ Lead captured successfully!")
    print(f"   Name     : {name}")
    print(f"   Email    : {email}")
    print(f"   Platform : {platform}")
    print(f"   Time     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}\n")

    return {
        "success": True,
        "message": f"Lead captured successfully: {name}, {email}, {platform}",
        "lead": {
            "name": name,
            "email": email,
            "platform": platform,
            "captured_at": datetime.now().isoformat()
        }
    }


def validate_email(email: str) -> bool:
    """Basic email validation."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def extract_email_from_text(text: str) -> str | None:
    """Try to extract an email address from free-form text."""
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    match = re.search(pattern, text)
    return match.group(0) if match else None


SUPPORTED_PLATFORMS = [
    "YouTube", "Instagram", "TikTok", "Facebook",
    "Twitter", "X", "LinkedIn", "Twitch", "Other"
]
