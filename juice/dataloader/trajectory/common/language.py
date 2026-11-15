"""English task text checks; select source English labels rather than translating."""

import unicodedata


def require_english_text(text, field, *, allow_numeric=False):
    if not isinstance(text, str) or not text.strip() or not any(
            character.isascii() and (character.isalpha() or (allow_numeric and character.isdigit()))
            for character in text):
        raise ValueError(f"{field} requires nonempty English text")
    if any(character.isalpha() and "LATIN" not in unicodedata.name(character, "") for character in text):
        raise ValueError(f"{field} violates the English-only task policy: non-Latin letters are not allowed")
    return text.strip()
