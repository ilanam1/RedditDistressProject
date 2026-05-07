import joblib
import numpy as np

from services.text_feature_service import TextFeatureService


class PredictionService:
    """
    טוען את המודלים מהמחברת ומריץ חיזוי על טקסטים חדשים.
    """

    def __init__(
        self,
        binary_model_path: str,
        type_model_path: str,
        keyword_rules_path: str
    ):
        self.binary_model = joblib.load(binary_model_path)
        self.type_model = joblib.load(type_model_path)
        self.keyword_rules = joblib.load(keyword_rules_path)

        self.feature_service = TextFeatureService(self.keyword_rules)

        self.suicidal_keywords = self.keyword_rules.get("suicidal_keywords", [])
        self.depression_keywords = self.keyword_rules.get("depression_keywords", [])

    def predict_text(
        self,
        text: str,
        distress_threshold: float = 0.45,
        suicidal_probability_override: float = 0.75,
        depression_sentiment_threshold: float = -0.45
    ) -> dict:
        """
        מקבל טקסט ומחזיר חיזוי:
        - האם יש מצוקה
        - סוג המצוקה
        - הסתברות
        - סיבה
        """

        sample = self.feature_service.build_feature_row(text)

        # שלב 1: מודל בינארי - מצוקה / ניטרלי
        distress_prob = float(self.binary_model.predict_proba(sample)[0, 1])
        distress_pred = int(distress_prob >= distress_threshold)

        result = {
            "distress_probability": distress_prob,
            "distress_prediction": "distress" if distress_pred == 1 else "neutral",
            "is_distress": distress_pred,
            "predicted_type": "neutral",
            "type_confidence": None,
            "reason": "no distress detected"
        }

        if distress_pred == 0:
            return result

        text_lower = str(text).lower()

        # שלב 2: מודל רב-מחלקתי - סוג המצוקה
        multi_pred = self.type_model.predict(sample)[0]

        suicidal_model_confidence = None

        if hasattr(self.type_model, "predict_proba"):
            try:
                probabilities = self.type_model.predict_proba(sample)[0]
                class_names = list(self.type_model.classes_)

                if "suicidal" in class_names:
                    suicidal_index = class_names.index("suicidal")
                    suicidal_model_confidence = float(probabilities[suicidal_index])

                result["type_confidence"] = float(np.max(probabilities))

            except Exception:
                suicidal_model_confidence = None

        has_suicidal_kw = self.feature_service.contains_keyword(
            text_lower,
            self.suicidal_keywords
        )

        has_depression_kw = self.feature_service.contains_keyword(
            text_lower,
            self.depression_keywords
        )

        neg_score = self.feature_service.negative_word_score(text_lower)
        sentiment_score = self.feature_service.sia.polarity_scores(text_lower)["compound"]

        # כלל 1: אם יש מילת מפתח חזקה
        if has_suicidal_kw:
            result["predicted_type"] = "suicidal"
            result["reason"] = "strong keyword detected"
            return result

        # כלל 2: אם המודל מאוד בטוח
        if suicidal_model_confidence is not None and suicidal_model_confidence >= suicidal_probability_override:
            result["predicted_type"] = "suicidal"
            result["reason"] = "multi-class model high confidence"
            return result

        # כלל 3: סימנים לשיח דיכאוני / רגשי שלילי
        if has_depression_kw or neg_score >= 2 or sentiment_score <= depression_sentiment_threshold:
            result["predicted_type"] = "depression"
            result["reason"] = "negative sentiment / depression indicators"
            return result

        # כלל 4: fallback למודל
        result["predicted_type"] = str(multi_pred)
        result["reason"] = "fallback to multi-class model"

        return result