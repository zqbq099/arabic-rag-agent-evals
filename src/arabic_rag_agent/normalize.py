"""Arabic text normalization and tokenization (standard library only)."""
from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (tashkeel) and tatweel
_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_TOKEN = re.compile(r"[0-9a-zA-Z؀-ۿ]+")

_CHAR_MAP = str.maketrans(
    {
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
)

# Small Arabic stopword set; kept explicit and auditable rather than imported.
STOPWORDS = {
    "في", "من", "الي", "على", "عن", "ما", "ماذا", "كيف", "هل", "متى", "اين",
    "هو", "هي", "ان", "أن", "مع", "عند", "بعد", "قبل", "لدى", "بين", "غير",
    "كل", "اي", "أي", "هذا", "هذه", "ذلك", "التي", "الذي", "كان", "يكون",
    "تم", "يتم", "او", "أو", "و", "ثم", "اذا", "إذا", "ل", "ب", "ك",
}


def normalize(text: str) -> str:
    """Normalize Arabic orthography so spelling variants match.

    Unifies alef/hamza forms, teh marbuta, alef maksura, strips diacritics
    and tatweel, and lowercases Latin text. Numbers are preserved because
    enterprise policies hinge on them (days, percentages, thresholds).
    """
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_CHAR_MAP)
    return text.lower()


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    # Strip the definite article prefix "ال" for matching (الاجازه -> اجازه),
    # only when the remaining stem is at least 3 characters.
    stemmed: list[str] = []
    for tok in tokens:
        if tok.startswith("ال") and len(tok) > 4:
            tok = tok[2:]
        stemmed.append(tok)
    if drop_stopwords:
        stemmed = [t for t in stemmed if t not in STOPWORDS]
    return stemmed
