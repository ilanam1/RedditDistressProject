import os
import re
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class PredictionService:
    """
    Service שמטעין את מודלי ה-Deep Learning ומבצע חיזוי על טקסטים מ-Reddit.

    המערכת עובדת בשני שלבים:
    1. מודל בינארי: Neutral / Distress
    2. מודל סוג מצוקה: Depression / Suicidal

    בנוסף יש שכבת החלטה מבוססת חוקים כדי לטפל במקרים רגישים:
    - שלילה כמו: I am not suicidal
    - דיכאון רגיל שלא אמור להפוך אוטומטית לאובדנות
    - ביטויים ישירים חזקים שדורשים סיווג Suicidal
    """

    def __init__(
        self,
        binary_model_path: str = "saved_models/best_binary_distress_model_dl.keras",
        type_model_path: str = "saved_models/best_distress_type_model_dl.keras",
        tokenizer_path: str = "saved_models/dl_tokenizer.pkl",
        max_len: int = 200,
        distress_threshold: float = 0.65,
        type_threshold: float = None,
        suicidal_model_threshold: float = 0.985,
        direct_signal_distress_threshold: float = 0.45
    ):
        self.binary_model_path = self._resolve_path(binary_model_path)
        self.type_model_path = self._resolve_path(type_model_path)
        self.tokenizer_path = self._resolve_path(tokenizer_path)

        self.max_len = max_len

        # סף ברירת מחדל למודל 1
        self.distress_threshold = distress_threshold

        # תמיכה בשם הישן type_threshold כדי לא לשבור קוד ישן בפרויקט
        if type_threshold is not None:
            self.suicidal_model_threshold = type_threshold
        else:
            self.suicidal_model_threshold = suicidal_model_threshold

        # אם יש ביטוי ישיר חזק, מספיק שמודל המצוקה לא יהיה נמוך מדי
        self.direct_signal_distress_threshold = direct_signal_distress_threshold

        self._validate_model_files()

        print("Loading prediction models...")

        self.binary_model = load_model(self.binary_model_path)
        self.type_model = load_model(self.type_model_path)

        with open(self.tokenizer_path, "rb") as file:
            self.tokenizer = pickle.load(file)

        print("Prediction models loaded successfully.")

    @staticmethod
    def _resolve_path(path: str) -> str:
        """
        הופך נתיב יחסי לנתיב מלא ביחס לשורש הפרויקט.
        כך הקוד יעבוד גם אם Streamlit מורץ ממיקום קצת שונה.
        """

        if os.path.isabs(path):
            return path

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(project_root, path)

    def _validate_model_files(self):
        """
        בדיקה שכל קבצי המודל קיימים לפני הרצה.
        """

        required_files = [
            self.binary_model_path,
            self.type_model_path,
            self.tokenizer_path
        ]

        missing_files = [
            file_path for file_path in required_files
            if not os.path.exists(file_path)
        ]

        if missing_files:
            raise FileNotFoundError(
                "Missing model files:\n" + "\n".join(missing_files)
            )

    @staticmethod
    def clean_text(text: str) -> str:
        """
        ניקוי טקסט זהה ככל האפשר לניקוי שהיה באימון.
        חשוב:
        לא מוחקים stopwords.
        לא מוחקים not / no / never.
        """

        text = str(text).lower()

        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)

        text = re.sub(r"u/\w+", " ", text)
        text = re.sub(r"r/\w+", " ", text)

        # שמירה על שלילות
        text = re.sub(r"can't", "can not", text)
        text = re.sub(r"cannot", "can not", text)
        text = re.sub(r"won't", "will not", text)
        text = re.sub(r"n't", " not", text)

        text = re.sub(r"[^a-zA-Z0-9'\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        return text

    @staticmethod
    def _extract_probability(model_output) -> float:
        """
        מחלץ הסתברות מתוך הפלט של Keras בצורה בטוחה.
        """

        arr = np.array(model_output)

        if arr.size == 0:
            return 0.0

        return float(arr.reshape(-1)[0])

    def prepare_text(self, text: str):
        """
        הופך טקסט גולמי לקלט מספרי שמתאים למודל Keras.
        """

        cleaned_text = self.clean_text(text)

        sequence = self.tokenizer.texts_to_sequences([cleaned_text])

        padded_sequence = pad_sequences(
            sequence,
            maxlen=self.max_len,
            padding="post",
            truncating="post"
        )

        return padded_sequence, cleaned_text

    def contains_negated_suicidal_phrase(self, text: str) -> bool:
        """
        מזהה מקרים שבהם מופיעה מילת אובדנות אבל בתוך שלילה.
        """

        text = self.clean_text(text)

        negated_patterns = [
            r"\bnot\s+suicidal\b",
            r"\bnot\s+suicide\b",
            r"\bno\s+suicidal\b",
            r"\bno\s+suicide\b",
            r"\bnever\s+suicidal\b",
            r"\bnever\s+suicide\b",

            r"\bdo\s+not\s+want\s+to\s+die\b",
            r"\bdont\s+want\s+to\s+die\b",
            r"\bdon't\s+want\s+to\s+die\b",

            r"\bdo\s+not\s+want\s+to\s+kill\s+myself\b",
            r"\bdont\s+want\s+to\s+kill\s+myself\b",
            r"\bdon't\s+want\s+to\s+kill\s+myself\b",

            r"\bnot\s+going\s+to\s+kill\s+myself\b",
            r"\bnot\s+planning\s+to\s+kill\s+myself\b",
            r"\bnot\s+thinking\s+about\s+suicide\b",
            r"\bnot\s+thinking\s+of\s+suicide\b",
        ]

        for pattern in negated_patterns:
            if re.search(pattern, text):
                return True

        return False

    def contains_depression_signal(self, text: str) -> bool:
        """
        מזהה ביטויים שמתאימים יותר לדיכאון / מצוקה רגשית,
        אך לא בהכרח לאובדנות.
        """

        text = self.clean_text(text)

        depression_patterns = [
            r"\blonely\b",
            r"\bempty\b",
            r"\bexhausted\b",
            r"\bsad\b",
            r"\bdepressed\b",
            r"\bdepression\b",
            r"\bhopeless\b",
            r"\bworthless\b",
            r"\banxiety\b",
            r"\bstressed\b",
            r"\boverwhelmed\b",
            r"\bburned\s+out\b",
            r"\bburnt\s+out\b",

            r"\bnot\s+happy\b",
            r"\bnot\s+feeling\s+well\b",
            r"\bfeel\s+bad\b",
            r"\bfeel\s+empty\b",
            r"\bnothing\s+feels\s+enjoyable\b",
            r"\bdo\s+not\s+enjoy\b",
            r"\bdont\s+enjoy\b",
            r"\btired\s+of\s+everything\b",
            r"\bmentally\s+tired\b",
        ]

        for pattern in depression_patterns:
            if re.search(pattern, text):
                return True

        return False

    def contains_direct_suicidal_signal(self, text: str) -> bool:
        """
        מזהה ביטויים ישירים וחזקים של אובדנות.
        חשוב:
        לא כל הופעה של suicidal מספיקה.
        קודם מטפלים בשלילה, ורק אחר כך בודקים ביטויים ישירים.
        """

        text = self.clean_text(text)

        direct_patterns = [
            r"\bi\s+am\s+suicidal\b",
            r"\bi\s+feel\s+suicidal\b",
            r"\bi\s+want\s+to\s+die\b",
            r"\bwant\s+to\s+die\b",
            r"\bkill\s+myself\b",
            r"\bend\s+my\s+life\b",
            r"\bgoing\s+to\s+end\s+it\b",
        ]

        for pattern in direct_patterns:
            if re.search(pattern, text):
                return True

        return False

    def predict_text(self, text: str, distress_threshold_override: float = None) -> dict:
        """
        מקבל טקסט ומחזיר חיזוי בפורמט שתואם לדאשבורד הקיים.

        distress_threshold_override:
        מאפשר ל-RedditController לשלוח סף דינמי לפי subreddit.
        """

        original_text = str(text)
        x, cleaned_text = self.prepare_text(original_text)

        threshold_used = (
            float(distress_threshold_override)
            if distress_threshold_override is not None
            else float(self.distress_threshold)
        )

        if len(cleaned_text.split()) <= 1:
            return {
                "is_distress": 0,
                "distress_prediction": "neutral",
                "distress_probability": 0.0,
                "predicted_type": "neutral",
                "type_confidence": None,
                "reason": "text too short",
                "threshold_used": threshold_used
            }

        negated_suicidal = self.contains_negated_suicidal_phrase(original_text)
        depression_signal = self.contains_depression_signal(original_text)
        direct_suicidal_signal = self.contains_direct_suicidal_signal(original_text)

        # כלל 1: שלילה מפורשת של אובדנות
        if negated_suicidal:
            if depression_signal:
                return {
                    "is_distress": 1,
                    "distress_prediction": "distress",
                    "distress_probability": 0.0,
                    "predicted_type": "depression",
                    "type_confidence": 0.0,
                    "reason": "negated suicidal phrase with depression indicators",
                    "threshold_used": threshold_used
                }

            return {
                "is_distress": 0,
                "distress_prediction": "neutral",
                "distress_probability": 0.0,
                "predicted_type": "neutral",
                "type_confidence": None,
                "reason": "negated suicidal phrase detected",
                "threshold_used": threshold_used
            }

        # מודל 1: Neutral vs Distress
        distress_output = self.binary_model.predict(x, verbose=0)
        distress_probability = self._extract_probability(distress_output)

        if distress_probability < threshold_used and not direct_suicidal_signal:
            return {
                "is_distress": 0,
                "distress_prediction": "neutral",
                "distress_probability": distress_probability,
                "predicted_type": "neutral",
                "type_confidence": None,
                "reason": "no distress detected by binary model",
                "threshold_used": threshold_used
            }

        # כלל 2: ביטוי ישיר וחזק
        if direct_suicidal_signal and distress_probability >= self.direct_signal_distress_threshold:
            return {
                "is_distress": 1,
                "distress_prediction": "distress",
                "distress_probability": distress_probability,
                "predicted_type": "suicidal",
                "type_confidence": distress_probability,
                "reason": "direct suicidal signal detected",
                "threshold_used": threshold_used
            }

        # מודל 2: Depression vs Suicidal
        type_output = self.type_model.predict(x, verbose=0)
        suicidal_probability = self._extract_probability(type_output)

        if depression_signal and not direct_suicidal_signal:
            return {
                "is_distress": 1,
                "distress_prediction": "distress",
                "distress_probability": distress_probability,
                "predicted_type": "depression",
                "type_confidence": suicidal_probability,
                "reason": "depression indicators detected",
                "threshold_used": threshold_used
            }

        if suicidal_probability >= self.suicidal_model_threshold:
            return {
                "is_distress": 1,
                "distress_prediction": "distress",
                "distress_probability": distress_probability,
                "predicted_type": "suicidal",
                "type_confidence": suicidal_probability,
                "reason": "DL type model detected suicidal class",
                "threshold_used": threshold_used
            }

        return {
            "is_distress": 1,
            "distress_prediction": "distress",
            "distress_probability": distress_probability,
            "predicted_type": "depression",
            "type_confidence": suicidal_probability,
            "reason": "distress detected, defaulted to depression",
            "threshold_used": threshold_used
        }