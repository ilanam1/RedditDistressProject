import re
import pandas as pd
import nltk

from nltk.sentiment import SentimentIntensityAnalyzer


class TextFeatureService:
    """
    בונה את הפיצ'רים שהמודל צריך לקבל.
    חייב להיות תואם למחברת שבה אימנת את המודל.
    """

    def __init__(self, keyword_rules: dict):
        nltk.download("vader_lexicon", quiet=True)

        self.sia = SentimentIntensityAnalyzer()

        self.text_col = "lemmatized_text"

        self.suicidal_keywords = keyword_rules.get("suicidal_keywords", [])
        self.depression_keywords = keyword_rules.get("depression_keywords", [])
        self.negative_words = keyword_rules.get("negative_words", [])

    @staticmethod
    def clean_text(text: str) -> str:
        """
        ניקוי בסיסי לטקסטים מ-Reddit.
        אם במחברת יש פונקציית ניקוי אחרת, כדאי להעתיק אותה לכאן.
        """
        text = str(text)

        # הסרת קישורים
        text = re.sub(r"http\S+|www\S+", " ", text)

        # הסרת שמות משתמש
        text = re.sub(r"u/\w+", " ", text)

        # הסרת subreddits
        text = re.sub(r"r/\w+", " ", text)

        # רווחים מיותרים
        text = re.sub(r"\s+", " ", text).strip()

        return text

    @staticmethod
    def contains_keyword(text: str, keyword_list: list) -> int:
        text = str(text).lower()
        return int(any(keyword.lower() in text for keyword in keyword_list))

    @staticmethod
    def keyword_count(text: str, keyword_list: list) -> int:
        text = str(text).lower()
        return sum(1 for keyword in keyword_list if keyword.lower() in text)

    def negative_word_score(self, text: str) -> int:
        text = str(text).lower()
        return sum(1 for word in self.negative_words if str(word).lower() in text)

    def build_feature_row(self, text: str) -> pd.DataFrame:
        """
        מקבל טקסט אחד ומחזיר DataFrame עם כל העמודות שהמודל דורש.
        """

        text = self.clean_text(text)

        letters = [ch for ch in text if ch.isalpha()]
        upper_letters = [ch for ch in letters if ch.isupper()]

        sentiment = self.sia.polarity_scores(text)

        row = {
            self.text_col: text,

            "char_count": len(text),
            "word_count": len(text.split()),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "caps_ratio": (len(upper_letters) / len(letters)) if len(letters) > 0 else 0.0,
            "has_caps": int(any(ch.isupper() for ch in text)),

            "has_suicidal_keywords": self.contains_keyword(text, self.suicidal_keywords),
            "has_depression_keywords": self.contains_keyword(text, self.depression_keywords),
            "suicidal_keyword_count": self.keyword_count(text, self.suicidal_keywords),
            "depression_keyword_count": self.keyword_count(text, self.depression_keywords),
            "negative_word_score": self.negative_word_score(text),

            "sentiment_compound": sentiment["compound"],
            "sentiment_neg": sentiment["neg"],

            "text_length_lemmatized": len(text)
        }

        return pd.DataFrame([row])