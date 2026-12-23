import re


_WIFI_SPELLING = re.compile(r"\bwi[\s-]*fi\b", re.IGNORECASE)


def normalize_complaint_text(text: str) -> str:
    """Normalize common Wi-Fi spellings while preserving model vocabulary."""
    return _WIFI_SPELLING.sub("wi-fi", text.lower())
