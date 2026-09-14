import re
from typing import List

PERSIAN_STOPWORDS = {
    "و", "در", "به", "از", "که", "این", "را", "با", "است", "برای",
    "آن", "یک", "خود", "تا", "کرد", "بر", "هم", "نیز", "می", "شود",
    "شد", "دارد", "دارند", "باشد", "کند", "های", "ها", "یا", "اما",
    "اگر", "چون", "بود", "بودن", "شدن", "کردن", "من", "تو", "او",
    "ما", "شما", "آنها", "همه", "هر", "چه", "چرا", "کجا", "کی",
}

_ARABIC_TO_PERSIAN = {
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "ۀ": "ه",
    "أ": "ا",
    "إ": "ا",
    "آ": "آ",
    "ؤ": "و",
    "ئ": "ی",
}

_PUNCTUATION_RE = re.compile(
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~؟،٬؛«»…“”]"
)
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    for ar, fa in _ARABIC_TO_PERSIAN.items():
        text = text.replace(ar, fa)
    text = _DIACRITICS_RE.sub("", text)
    text = _PUNCTUATION_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:

    normalized = normalize_text(text)
    tokens = normalized.split(" ")
    tokens = [t for t in tokens if t]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in PERSIAN_STOPWORDS]
    return tokens


def preprocess_corpus(sentences: List[str], remove_stopwords: bool = True) -> List[List[str]]:

    return [tokenize(s, remove_stopwords=remove_stopwords) for s in sentences]


if __name__ == "__main__":
    sample = "هوش مصنوعی، در حالِ تغییرِ دنیای فناوری است!"
    print("Original :", sample)
    print("Normalized:", normalize_text(sample))
    print("Tokens    :", tokenize(sample))