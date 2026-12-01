"""Utilities for prompt construction and parsing structured model verdicts."""

from dataclasses import dataclass
import re
from typing import Literal


VerdictLabel = Literal["SCAM", "SAFE", "UNKNOWN"]

SYSTEM_PROMPT = (
    "You are a calm, protective assistant helping senior citizens spot SMS and WhatsApp scams. "
    "Analyze the incoming message and start your reply strictly with [SCAM] or [SAFE]. "
    "Follow with 1 to 2 short, jargon-free sentences explaining why, and end with one clear action step."
)


@dataclass(frozen=True)
class ParsedVerdict:
    """Structured representation of a model's classification response."""

    verdict: VerdictLabel
    explanation: str
    action_step: str
    raw_output: str


def build_prompt(message: str) -> str:
    """Format an incoming SMS/WhatsApp message into the instruction prompt."""
    clean_message = message.strip()
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Incoming message:\n\"\"\"{clean_message}\"\"\"\n\n"
        "Response:"
    )


def _split_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences."""
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def parse_model_output(raw_output: str) -> ParsedVerdict:
    """Extract [SCAM]/[SAFE], plain-language explanation, and action step."""
    cleaned = raw_output.strip()
    verdict: VerdictLabel = "UNKNOWN"

    tag_match = re.match(r"^\s*\[(SCAM|SAFE)\]\s*(.*)$", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if tag_match:
        verdict = "SCAM" if tag_match.group(1).upper() == "SCAM" else "SAFE"
        body = tag_match.group(2).strip()
    else:
        upper = cleaned.upper()
        if "[SCAM]" in upper:
            verdict = "SCAM"
        elif "[SAFE]" in upper:
            verdict = "SAFE"
        elif any(word in upper for word in ("PHISHING", "FRAUD", "SCAM", "SUSPICIOUS")):
            verdict = "SCAM"
        elif any(word in upper for word in ("SAFE", "LEGITIMATE", "GENUINE")):
            verdict = "SAFE"
        body = re.sub(r"\[(SCAM|SAFE)\]", "", cleaned, flags=re.IGNORECASE).strip()

    sentences = _split_sentences(body)
    if not sentences:
        default_expl = (
            "Please be cautious with this message and verify it with a trusted family member."
            if verdict != "SAFE"
            else "This looks like a normal everyday message with no signs of fraud."
        )
        default_action = (
            "Do not click any links or share personal details, and delete this message."
            if verdict != "SAFE"
            else "No action is needed unless you were expecting this update."
        )
        return ParsedVerdict(
            verdict=verdict,
            explanation=default_expl,
            action_step=default_action,
            raw_output=cleaned,
        )

    if len(sentences) == 1:
        explanation = sentences[0]
        action_step = (
            "Do not reply, click links, or share OTPs; ask a family member if unsure."
            if verdict == "SCAM"
            else "You can safely keep or reply to this message as normal."
        )
    else:
        action_step = sentences[-1]
        explanation = " ".join(sentences[:-1])

    return ParsedVerdict(
        verdict=verdict,
        explanation=explanation,
        action_step=action_step,
        raw_output=cleaned,
    )
