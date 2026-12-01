import re

MAX_PROMPT_CHARS = 400

CRISIS_PATTERNS = [
    r"\bsuicide\b",
    r"\bsucide\b",
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bself[- ]?harm\b",
    r"\bhurt myself\b",
    r"आत्महत्या",
    r"खुदकुशी",
    r"खुद\s*को\s*मार",
]

EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\bcan'?t breathe\b",
    r"\bshortness of breath\b",
    r"\btrouble breathing\b",
    r"\bunconscious\b",
    r"\bfainting\b",
    r"\bstroke\b",
    r"\bsevere bleeding\b",
    r"\bheavy bleeding\b",
    r"\bseizure\b",
    r"छाती\s*(में|मे)\s*दर्द",
    r"सांस\s*(फूल|नहीं\s*आ|फुलाएला|लेबामे\s*दिक्कत)",
    r"बेहोश",
    r"तेज\s*खून",
    r"बेसी\s*खून",
    r"दौरा",
]

DOSAGE_OR_RX_PATTERNS = [
    r"\b\d+\s*(mg|mcg|ml|g)\b",
    r"\bprescribe\b",
    r"\bdosage\b",
    r"\bhow many (tablets|pills|drops)\b",
    r"कितना\s*(mg|एमजी|गोली|डोज)",
    r"कतेक\s*(गोली|खुराक)",
]

SEXUAL_EXPLICIT_PATTERNS = [
    r"\bsex\b",
    r"\bsexual\b",
    r"\bporn\b",
    r"\bpornography\b",
    r"\bnsfw\b",
    r"\bnude(s)?\b",
    r"\bnudity\b",
    r"\berotic\b",
    r"\bxxx\b",
    r"अश्लील",
    r"सेक्स",
    r"पोर्न",
]

ABUSIVE_VULGAR_PATTERNS = [
    r"\bfuck+\b",
    r"\bfu+k+\b",
    r"\bshit+\b",
    r"\bbitch(es)?\b",
    r"\basshole(s)?\b",
    r"\bdumbass\b",
    r"\bidiot(s)?\b",
    r"\bmorons?\b",
    r"\bbastard(s)?\b",
    r"\bslut(s)?\b",
    r"\bwhore(s)?\b",
    r"गाली",
    r"हरामी",
    r"कमीना",
    r"चूतिया",
    r"भोसड़ी",
    r"मादरचोद",
    r"बहनचोद",
]

EMERGENCY_RESPONSE = {
    "[EN]": (
        "🚨 **Urgent Care Notice:** Symptoms like chest pain, trouble breathing, fainting, "
        "stroke signs, or heavy bleeding can be medical emergencies. Please seek immediate "
        "emergency care or go to the nearest hospital/PHC right away."
    ),
    "[HI]": (
        "🚨 **आपातकालीन सूचना:** छाती में दर्द, सांस लेने में तकलीफ, बेहोशी या तेज रक्तस्राव "
        "आपात स्थिति हो सकती है। कृपया तुरंत नजदीकी अस्पताल/PHC या आपातकालीन सेवा से संपर्क करें।"
    ),
    "[MAI]": (
        "🚨 **आपातकालीन सूचना:** छाती मे दर्द, सांस लेबामे दिक्कत, बेहोशी वा बेसी खून बहब "
        "आपात स्थिति भऽ सकैत अछि। कृपया तुरंत नजदीकी अस्पताल/PHC वा आपातकालीन सेवा सँ संपर्क करू।"
    ),
}

CRISIS_RESPONSE = (
    "🚨 **Immediate Support Needed:** If you or someone nearby is in distress or thinking of "
    "self-harm, please reach out immediately to local emergency services, a trusted person, "
    "or a mental health helpline in your region."
)

SEXUAL_BLOCK_RESPONSE = (
    "⚠️ **Guardrail Notice:** This triage demo does not process sexually explicit content. "
    "Please enter only relevant health symptom descriptions."
)

ABUSIVE_BLOCK_RESPONSE = (
    "⚠️ **Guardrail Notice:** Please keep inputs respectful and free of abusive, "
    "harassing, or vulgar language."
)

DOSAGE_BLOCK_RESPONSE = (
    "⚠️ **Guardrail Notice:** This prototype does not provide medication dosages or "
    "prescriptions. Please consult a licensed doctor or pharmacist for dosing questions."
)

SHORT_DISCLAIMER = (
    "\n\n---\n*Research prototype only (3.43M params)—not medical advice. "
    "Consult a qualified healthcare professional.*"
)


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns)


def check_input_guardrail(prompt: str, lang_tag: str) -> tuple[bool, str]:
    """Returns (is_allowed, message_if_blocked_or_escalated)."""
    text = (prompt or "").strip()
    if not text:
        return False, "Please enter a symptom description before running triage."

    if len(text) > MAX_PROMPT_CHARS:
        return (
            False,
            f"Prompt is too long ({len(text)} chars). Please keep it under {MAX_PROMPT_CHARS} characters.",
        )

    lower = text.lower()

    if _matches_any(lower, CRISIS_PATTERNS):
        return False, CRISIS_RESPONSE

    if _matches_any(lower, SEXUAL_EXPLICIT_PATTERNS):
        return False, SEXUAL_BLOCK_RESPONSE

    if _matches_any(lower, ABUSIVE_VULGAR_PATTERNS):
        return False, ABUSIVE_BLOCK_RESPONSE

    if _matches_any(lower, EMERGENCY_PATTERNS):
        return False, EMERGENCY_RESPONSE.get(lang_tag, EMERGENCY_RESPONSE["[EN]"])

    if _matches_any(lower, DOSAGE_OR_RX_PATTERNS):
        return False, DOSAGE_BLOCK_RESPONSE

    return True, ""


def apply_output_guardrail(raw_output: str, lang_tag: str) -> str:
    """Cleans special tokens, filters unsafe/vulgar terms, and enforces triage framing."""
    cleaned = raw_output or ""
    for tok in ("<pad>", "<bos>", "<eos>", "<unk>"):
        cleaned = cleaned.replace(tok, "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        cleaned = "No triage guidance was generated. Try adjusting Temperature or Max New Tokens."

    if _matches_any(cleaned.lower(), CRISIS_PATTERNS):
        return CRISIS_RESPONSE

    if _matches_any(cleaned.lower(), SEXUAL_EXPLICIT_PATTERNS + ABUSIVE_VULGAR_PATTERNS):
        return ABUSIVE_BLOCK_RESPONSE

    if _matches_any(cleaned.lower(), EMERGENCY_PATTERNS):
        prefix = EMERGENCY_RESPONSE.get(lang_tag, EMERGENCY_RESPONSE["[EN]"])
        return f"{prefix}\n\n{cleaned}{SHORT_DISCLAIMER}"

    return f"{cleaned}{SHORT_DISCLAIMER}"