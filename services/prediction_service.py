import os
import re
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class PredictionService:
    """
    Service שמטעין את מודלי ה-Deep Learning החדשים ומבצע חיזוי על טקסטים מ-Reddit.

    המערכת עובדת בשני שלבים:
    1. מודל בינארי: האם יש מצוקה או ניטרלי.
    2. מודל סוג מצוקה: depression / suicidal.

    הפלט נשמר באותו מבנה שהיה קודם כדי לא לשבור את הדאשבורד.
    """

    def __init__(
        self,
        binary_model_path: str = "saved_models/best_binary_distress_model_dl.keras",
        type_model_path: str = "saved_models/best_distress_type_model_dl.keras",
        tokenizer_path: str = "saved_models/dl_tokenizer.pkl",
        max_len: int = 250,
        distress_threshold: float = 0.5,
        type_threshold: float = 0.5
    ):
        self.binary_model_path = binary_model_path
        self.type_model_path = type_model_path
        self.tokenizer_path = tokenizer_path

        self.max_len = max_len
        self.distress_threshold = distress_threshold
        self.type_threshold = type_threshold

        self._validate_model_files()

        self.binary_model = load_model(self.binary_model_path)
        self.type_model = load_model(self.type_model_path)

        with open(self.tokenizer_path, "rb") as file:
            self.tokenizer = pickle.load(file)

        # מילים כלליות בלבד לצורך הסבר החלטה בדאשבורד.
        # הן לא מחליפות את המודל, אלא רק עוזרות לתת reason קריא.
        self.suicidal_keywords = [
            "suicide", "suicidal", "kill myself", "end my life",
            "want to die", "don't want to live", "no reason to live"
        ]

        self.depression_keywords = [
            "depressed", "depression", "hopeless", "worthless",
            "empty", "lonely", "sad", "tired of life", "anxiety"
        ]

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
        ניקוי בסיסי של טקסט Reddit לפני שליחה ל-tokenizer.
        חשוב: אם במחברת האימון היה ניקוי אחר לגמרי, כדאי להעתיק אותו לכאן.
        """

        text = str(text).lower()

        # הסרת קישורים
        text = re.sub(r"http\S+|www\S+", " ", text)

        # הסרת שמות משתמשים
        text = re.sub(r"u/\w+", " ", text)

        # הסרת שמות subreddits
        text = re.sub(r"r/\w+", " ", text)

        # השארת אותיות, מספרים וסימני פיסוק בסיסיים
        text = re.sub(r"[^a-zA-Z0-9\s!?.,']", " ", text)

        # ניקוי רווחים כפולים
        text = re.sub(r"\s+", " ", text).strip()

        return text

    @staticmethod
    def contains_keyword(text: str, keywords: list) -> bool:
        """
        בדיקה האם קיימת מילת מפתח בטקסט.
        """

        text = str(text).lower()

        return any(keyword.lower() in text for keyword in keywords)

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

    @staticmethod
    def _extract_probability(model_output) -> float:
        """
        מחלץ הסתברות מתוך הפלט של Keras בצורה בטוחה.
        מתאים גם לפלט בצורת [[0.83]] וגם לצורות אחרות.
        """

        arr = np.array(model_output)

        if arr.size == 0:
            return 0.0

        return float(arr.reshape(-1)[0])

    def _predict_distress_type(self, x, cleaned_text: str) -> tuple:
        """
        חיזוי סוג המצוקה.

        לפי המודל שהעלית, גם מודל סוג המצוקה מחזיר יחידה אחת עם sigmoid.
        לכן אנו מתייחסים אליו כבינארי:
        probability >= threshold  -> suicidal
        probability < threshold   -> depression

        אם באימון שלכם הסדר הפוך, צריך להחליף בין depression לבין suicidal כאן בלבד.
        """

        type_output = self.type_model.predict(x, verbose=0)
        suicidal_probability = self._extract_probability(type_output)

        has_suicidal_keyword = self.contains_keyword(
            cleaned_text,
            self.suicidal_keywords
        )

        has_depression_keyword = self.contains_keyword(
            cleaned_text,
            self.depression_keywords
        )

        # כלל הגנה: אם קיימת מילת מפתח חזקה של אובדנות, נסווג כ-suicidal.
        if has_suicidal_keyword:
            return "suicidal", suicidal_probability, "strong suicidal keyword detected"

        # חיזוי לפי מודל סוג המצוקה
        if suicidal_probability >= self.type_threshold:
            return "suicidal", suicidal_probability, "DL type model prediction"

        # אם יש סימני דיכאון או שהמודל לא עבר את הסף
        if has_depression_keyword:
            return "depression", 1.0 - suicidal_probability, "depression indicators detected"

        return "depression", 1.0 - suicidal_probability, "DL type model prediction"

    def predict_text(self, text: str) -> dict:
        """
        מקבל טקסט ומחזיר חיזוי בפורמט שתואם לקוד הישן ולדאשבורד.

        הפלט כולל:
        - is_distress
        - distress_prediction
        - distress_probability
        - predicted_type
        - type_confidence
        - reason
        """

        x, cleaned_text = self.prepare_text(text)

        # שלב 1: חיזוי בינארי — מצוקה / ניטרלי
        distress_output = self.binary_model.predict(x, verbose=0)
        distress_probability = self._extract_probability(distress_output)

        is_distress = int(distress_probability >= self.distress_threshold)

        result = {
            "is_distress": is_distress,
            "distress_prediction": "distress" if is_distress == 1 else "neutral",
            "distress_probability": distress_probability,
            "predicted_type": "neutral",
            "type_confidence": None,
            "reason": "no distress detected"
        }

        # אם אין מצוקה — לא מפעילים את מודל סוג המצוקה
        if is_distress == 0:
            return result

        # שלב 2: סוג המצוקה — depression / suicidal
        predicted_type, type_confidence, reason = self._predict_distress_type(
            x,
            cleaned_text
        )

        result["predicted_type"] = predicted_type
        result["type_confidence"] = float(type_confidence)
        result["reason"] = reason

        return result