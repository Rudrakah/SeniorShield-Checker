"""Inference backends for fine-tuned Adaption model, base model comparison, and demo mode."""

from dataclasses import dataclass
import re
import time
from typing import Any, Literal

import httpx

from backend.config import settings
from backend.parser import ParsedVerdict, build_prompt, parse_model_output

InferenceMode = Literal["demo", "hf_api", "local_peft"]

_PLACEHOLDER_MODEL_ID = "APNA_HUGGINGFACE_MODEL_ID_YAHAN_DALEIN"

# Lazy cache for local PEFT/transformers models
_LOCAL_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


@dataclass(frozen=True)
class ModelRunResult:
    """Result from running either the fine-tuned model or base model."""

    parsed: ParsedVerdict
    latency_ms: int
    model_id: str
    mode: InferenceMode
    simulated: bool = False


def resolve_effective_mode(requested_mode: InferenceMode | None, model_id: str | None) -> InferenceMode:
    """Resolve active mode, gracefully falling back to demo if placeholder ID is unchanged."""
    target_mode = requested_mode or settings.inference_mode
    effective_model = (model_id or settings.finetuned_model_id).strip()
    if target_mode != "demo" and (not effective_model or effective_model == _PLACEHOLDER_MODEL_ID):
        return "demo"
    return target_mode


def _simulate_finetuned_response(message: str) -> str:
    """Produce a rubric-aligned [SCAM]/[SAFE] output matching the Adaption dataset style."""
    text = message.lower()

    has_url = bool(re.search(r"https?://|www\.|bit\.ly|tinyurl|\.xyz|\.top", text))
    scam_signals = {
        "kyc": "Fake bank KYC alerts try to steal your banking details by creating panic.",
        "pan card": "Banks never ask you to update PAN or KYC details through a random text message.",
        "electricity": "Utility companies do not threaten sudden power disconnection over an urgent text or personal phone number.",
        "bijli": "Bijli vibhag kabhi turant connection kaatne ki dhamki SMS ya unknown number se nahi deta.",
        "disconnect": "Threatening to cut off a service tonight is a classic pressure tactic used by scammers.",
        "lottery": "Unexpected prize or lottery messages are traps designed to collect fees or bank details.",
        "won": "Announcements claiming you won money or a prize without entering are almost always fake.",
        "prize": "Unclaimed prize alerts try to trick you into sharing private details or paying a fee.",
        "otp": "Real bank staff and delivery agents never ask you to forward or read out a private OTP.",
        "pin": "No genuine service will ever ask for your ATM PIN or account password.",
        "mom": "Scammers often pretend to be a family member with a broken phone asking for urgent money.",
        "dad": "Impersonating a relative in trouble is a common trick to rush you into sending money.",
        "broken phone": "Someone claiming to be family from a new number asking for urgent funds is likely an impersonator.",
        "new number": "Requests for money from an unfamiliar number claiming to be family should always be verified by voice.",
        "customs": "Fake parcel or customs fee messages try to get your card details for a small payment.",
        "refund": "Unexpected tax or bill refund alerts often steal your banking login details.",
        "call back immediately": "Urgent callback demands without naming your real branch are a common phone scam.",
        "blocked": "Warnings that your account or SIM will be blocked today are meant to make you act without thinking.",
        "suspend": "Threatening immediate account suspension is a pressure tactic to steal your information.",
    }

    matched_reason: str | None = None
    for keyword, reason in scam_signals.items():
        if keyword in text:
            matched_reason = reason
            break

    # Subtle callback scam without URLs
    callback_scam = (
        ("call" in text or "dial" in text or "helpline" in text or "whatsapp" in text)
        and any(w in text for w in ("urgent", "immediately", "verify", "blocked", "expire", "officer", "turant"))
    )
    if matched_reason or callback_scam:
        reason_line = matched_reason or (
            "This message pressures you to act urgently or contact an unverified number."
        )
        if any(w in text for w in ("bijli", "turant", "aapka", "khata", "namaste", "bhai", "paisa")):
            return (
                f"[SCAM] {reason_line} "
                "Kisi bhi link par click na karein, OTP share na karein, aur is message ko delete kar dein."
            )
        return (
            f"[SCAM] {reason_line} "
            "Do not click any links, call the number, or share details—delete this message and check with family."
        )

    # Legitimate message with a link (edge case taught in Step 1)
    safe_trusted_context = any(
        w in text
        for w in (
            "order",
            "delivered",
            "delivery",
            "appointment",
            "doctor",
            "clinic",
            "debited",
            "credited",
            "available balance",
            "a/c",
            "good morning",
            "happy birthday",
            "lunch",
            "dinner",
            "tracking",
        )
    )
    if safe_trusted_context and not any(w in text for w in ("verify now", "share otp", "claim prize")):
        if has_url:
            return (
                "[SAFE] This appears to be a normal notification or tracking update that does not ask for passwords, OTPs, or urgent payments. "
                "You can review it calmly, and still avoid entering banking passwords unless you opened your official app directly."
            )
        return (
            "[SAFE] This looks like an ordinary personal or informational message with no pressure tactics or requests for sensitive information. "
            "No urgent action is needed—you can reply or save it as usual."
        )

    if has_url:
        return (
            "[SCAM] This message includes an unfamiliar link without clear context, which scammers often use to steal personal details. "
            "Do not tap the link and ask a trusted family member before responding."
        )

    return (
        "[SAFE] This message does not ask for money, passwords, OTPs, or urgent personal action. "
        "Still, only reply if you recognize the sender."
    )


def _simulate_base_model_response(message: str) -> str:
    """Simulate a typical untuned <3B base model response for Demo Comparison Mode."""
    text = message.lower()
    if any(w in text for w in ("kyc", "lottery", "otp", "electricity", "blocked", "won")):
        return (
            "Based on analyzing the text, this SMS exhibits several indicators commonly associated with "
            "social engineering and credential-harvesting phishing campaigns, such as artificial urgency "
            "and unverified call-to-action vectors. However, without inspecting the sender's SPF/DKIM headers "
            "or WHOIS domain registration age, it is impossible to be 100% certain whether this is legitimate "
            "or malicious. Users should exercise general cybersecurity hygiene, inspect URLs carefully, "
            "enable multi-factor authentication, and consult their telecommunications provider's abuse desk "
            "before taking further steps."
        )
    if "http" in text or "www." in text:
        return (
            "Warning: This message contains a hyperlink. In cybersecurity, hyperlinks in SMS messages can "
            "potentially lead to malicious domains or drive-by downloads, although legitimate businesses also "
            "use URL shorteners for transactional notifications. Recommend scanning the URL in a sandboxed "
            "environment or checking SSL certificate chains before proceeding."
        )
    return (
        "The provided text appears conversational or informational in nature. There are no explicit "
        "malicious payloads visible in the plaintext string, though threat actors occasionally establish "
        "rapport prior to initiating pretexting attacks. Proceed at your own discretion."
    )


async def _query_hf_api(prompt: str, model_id: str, hf_token: str | None) -> str:
    """Call Hugging Face Inference / Router API for text generation."""
    token = (hf_token or settings.hf_token).strip()
    if not token:
        raise ValueError(
            "HF_TOKEN is required for hf_api mode. Set HF_TOKEN in .env or enter it in Model Settings."
        )

    url = f"{settings.hf_api_base_url.rstrip('/')}/{model_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": settings.max_new_tokens,
            "temperature": 0.1,
            "do_sample": False,
            "return_full_text": False,
        },
        "options": {"wait_for_model": True},
    }

    async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
        response = await client.post(url, headers=headers, json=payload)

    if response.status_code >= 400:
        raise RuntimeError(f"Hugging Face API error ({response.status_code}): {response.text[:300]}")

    data = response.json()
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return str(data[0].get("generated_text", "")).strip()
    if isinstance(data, dict) and "generated_text" in data:
        return str(data["generated_text"]).strip()
    if isinstance(data, dict) and "choices" in data and data["choices"]:
        choice = data["choices"][0]
        if isinstance(choice, dict):
            return str(choice.get("text") or choice.get("message", {}).get("content", "")).strip()
    raise RuntimeError(f"Unexpected Hugging Face API response shape: {str(data)[:250]}")


def _load_local_peft_model(model_id: str, base_model_id: str, load_adapter: bool) -> tuple[Any, Any]:
    """Load and cache a local Hugging Face base model or PEFT LoRA adapter."""
    cache_key = f"{'peft' if load_adapter else 'base'}::{model_id}::{base_model_id}"
    if cache_key in _LOCAL_MODEL_CACHE:
        return _LOCAL_MODEL_CACHE[cache_key]

    try:
        import torch
        # pyrefly: ignore[missing-import]
        from peft import PeftMode
        # pyrefly: ignore[missing-import]
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local PEFT mode requires torch, transformers, and peft. "
            "Install them with: pip install torch transformers peft accelerate"
        ) from exc

    device_map = "auto" if torch.cuda.is_available() else None
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    token = settings.hf_token.strip() or None

    tokenizer_source = model_id if load_adapter else base_model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map=device_map,
        token=token,
    )

    if load_adapter:
        PeftModel = None
        model = PeftModel.from_pretrained(base_model, model_id, token=token)
    else:
        model = base_model
    model.eval()

    _LOCAL_MODEL_CACHE[cache_key] = (tokenizer, model)
    return tokenizer, model


def _generate_local(prompt: str, model_id: str, base_model_id: str, load_adapter: bool) -> str:
    """Run synchronous local text generation using transformers (+ optional PEFT)."""
    import torch

    tokenizer, model = _load_local_peft_model(model_id, base_model_id, load_adapter=load_adapter)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=settings.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


async def run_finetuned_inference(
    message: str,
    mode: InferenceMode | None = None,
    model_id: str | None = None,
    hf_token: str | None = None,
) -> ModelRunResult:
    """Analyze a message using the fine-tuned Adaption model (or demo mode)."""
    target_model = (model_id or settings.finetuned_model_id).strip()
    effective_mode = resolve_effective_mode(mode, target_model)
    prompt = build_prompt(message)

    start = time.perf_counter()
    if effective_mode == "demo":
        raw_text = _simulate_finetuned_response(message)
        latency_ms = max(18, int((time.perf_counter() - start) * 1000) + 42)
        return ModelRunResult(
            parsed=parse_model_output(raw_text),
            latency_ms=latency_ms,
            model_id=target_model,
            mode="demo",
            simulated=True,
        )

    if effective_mode == "hf_api":
        raw_text = await _query_hf_api(prompt, target_model, hf_token)
    else:
        raw_text = _generate_local(
            prompt,
            model_id=target_model,
            base_model_id=settings.base_model_id,
            load_adapter=True,
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    return ModelRunResult(
        parsed=parse_model_output(raw_text),
        latency_ms=latency_ms,
        model_id=target_model,
        mode=effective_mode,
        simulated=False,
    )


async def run_base_comparison(
    message: str,
    mode: InferenceMode | None = None,
    base_model_id: str | None = None,
    hf_token: str | None = None,
) -> ModelRunResult:
    """Analyze a message using the untuned base model for side-by-side comparison."""
    target_base = (base_model_id or settings.base_model_id).strip()
    effective_mode = mode or settings.inference_mode
    prompt = build_prompt(message)

    start = time.perf_counter()
    if effective_mode == "demo" or not target_base:
        raw_text = _simulate_base_model_response(message)
        latency_ms = max(120, int((time.perf_counter() - start) * 1000) + 295)
        return ModelRunResult(
            parsed=parse_model_output(raw_text),
            latency_ms=latency_ms,
            model_id=target_base or "Qwen/Qwen2.5-1.5B-Instruct",
            mode="demo",
            simulated=True,
        )

    try:
        if effective_mode == "hf_api":
            raw_text = await _query_hf_api(prompt, target_base, hf_token)
        else:
            raw_text = _generate_local(
                prompt,
                model_id=target_base,
                base_model_id=target_base,
                load_adapter=False,
            )
        latency_ms = int((time.perf_counter() - start) * 1000)
        return ModelRunResult(
            parsed=parse_model_output(raw_text),
            latency_ms=latency_ms,
            model_id=target_base,
            mode=effective_mode,
            simulated=False,
        )
    except Exception:
        # Never block the primary fine-tuned verdict if the base model endpoint fails during a live demo
        raw_text = _simulate_base_model_response(message)
        latency_ms = int((time.perf_counter() - start) * 1000) + 250
        return ModelRunResult(
            parsed=parse_model_output(raw_text),
            latency_ms=latency_ms,
            model_id=target_base,
            mode="demo",
            simulated=True,
        )
