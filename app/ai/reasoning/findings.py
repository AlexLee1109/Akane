"""Strict finding validation for execution, transport and archival."""

def validate_finding_text(text: object, limit: int) -> str:
    """Validate the text field after each backend verifies its own envelope."""
    if (not isinstance(text, str) or text.strip() in ('', '...', '…') or len(text) > limit
            or '<think>' in text or '</think>' in text):
        raise ValueError('Automatic finding text is missing, invalid, or oversized.')
    text.encode('utf-8')  # Reject non-scalar Unicode escapes before delivery or persistence.
    return text
