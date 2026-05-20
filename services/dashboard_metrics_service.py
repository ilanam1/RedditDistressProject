import pandas as pd
from collections import Counter
import re


class DashboardMetricsService:
    """
    Service שאחראי על חישוב מדדים עבור הדאשבורד.
    לא מציג כלום למסך - רק מחזיר נתונים מחושבים.
    """

    def __init__(self, predictions_path="data/reddit_predictions.csv"):
        self.predictions_path = predictions_path

    def load_predictions(self) -> pd.DataFrame:
        """
        טעינת קובץ החיזויים.
        """
        df = pd.read_csv(self.predictions_path)

        if "scraped_at" in df.columns:
            df["scraped_at"] = pd.to_datetime(df["scraped_at"], errors="coerce")

        return df

    def get_kpis(self, df: pd.DataFrame) -> dict:
        """
        חישוב מדדי KPI מרכזיים.
        """
        total_posts = len(df)

        distress_count = int(df["is_distress"].sum()) if "is_distress" in df.columns else 0
        neutral_count = total_posts - distress_count

        distress_rate = round((distress_count / total_posts) * 100, 2) if total_posts > 0 else 0

        avg_distress_probability = round(df["distress_probability"].mean(), 3) \
            if "distress_probability" in df.columns and total_posts > 0 else 0

        avg_comments = round(df["num_comments"].mean(), 2) \
            if "num_comments" in df.columns and total_posts > 0 else 0

        return {
            "total_posts": total_posts,
            "distress_count": distress_count,
            "neutral_count": neutral_count,
            "distress_rate": distress_rate,
            "avg_distress_probability": avg_distress_probability,
            "avg_comments": avg_comments
        }

    def get_type_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        התפלגות סוגי החיזוי: neutral / depression / suicidal.
        """
        if "predicted_type" not in df.columns:
            return pd.DataFrame(columns=["predicted_type", "count"])

        result = (
            df["predicted_type"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )

        result.columns = ["predicted_type", "count"]
        return result

    def get_subreddit_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        כמות פוסטים לפי subreddit.
        """
        if "subreddit" not in df.columns:
            return pd.DataFrame(columns=["subreddit", "count"])

        result = (
            df["subreddit"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )

        result.columns = ["subreddit", "count"]
        return result

    def get_distress_by_subreddit(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        אחוז מצוקה לפי subreddit.
        """
        if "subreddit" not in df.columns or "is_distress" not in df.columns:
            return pd.DataFrame(columns=["subreddit", "total_posts", "distress_posts", "distress_rate"])

        result = (
            df.groupby("subreddit")
            .agg(
                total_posts=("item_id", "count"),
                distress_posts=("is_distress", "sum")
            )
            .reset_index()
        )

        result["distress_rate"] = round((result["distress_posts"] / result["total_posts"]) * 100, 2)

        return result.sort_values("distress_rate", ascending=False)

    def get_top_risky_posts(self, df: pd.DataFrame, limit=10) -> pd.DataFrame:
        """
        החזרת הפוסטים עם הסתברות המצוקה הגבוהה ביותר.
        """
        if "distress_probability" not in df.columns:
            return pd.DataFrame()

        columns_to_show = [
            "subreddit",
            "title",
            "distress_prediction",
            "predicted_type",
            "distress_probability",
            "type_confidence",
            "reason",
            "score",
            "num_comments",
            "permalink"
        ]

        available_columns = [col for col in columns_to_show if col in df.columns]

        return (
            df.sort_values("distress_probability", ascending=False)
            .head(limit)[available_columns]
        )

    def get_reason_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        מציג למה המודל קיבל החלטה מסוימת.
        לדוגמה: keyword, sentiment, fallback וכו'.
        """
        if "reason" not in df.columns:
            return pd.DataFrame(columns=["reason", "count"])

        result = (
            df["reason"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )

        result.columns = ["reason", "count"]
        return result

    def get_recent_activity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        פעילות לפי זמן איסוף.
        שימושי אם מריצים כמה איסופים.
        """
        if "scraped_at" not in df.columns:
            return pd.DataFrame(columns=["scraped_at", "count"])

        temp = df.dropna(subset=["scraped_at"]).copy()

        if temp.empty:
            return pd.DataFrame(columns=["scraped_at", "count"])

        temp["scraped_hour"] = temp["scraped_at"].dt.floor("h")

        result = (
            temp.groupby("scraped_hour")
            .size()
            .reset_index(name="count")
        )

        return result

    def get_common_words(self, df: pd.DataFrame, top_n=30) -> pd.DataFrame:
        """
        חישוב מילים נפוצות בטקסטים שנמצאו כמצוקה.
        """
        if "full_text" not in df.columns:
            return pd.DataFrame(columns=["word", "count"])

        distress_df = df[df["is_distress"] == 1] if "is_distress" in df.columns else df

        text = " ".join(distress_df["full_text"].dropna().astype(str)).lower()

        # ניקוי בסיסי
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        words = text.split()

        stop_words = {
            "the", "and", "for", "that", "this", "with", "you", "are", "was",
            "but", "have", "not", "they", "from", "just", "like", "what",
            "when", "how", "why", "can", "all", "out", "get", "got", "about",
            "would", "there", "their", "your", "our", "his", "her", "she",
            "him", "them", "been", "were", "will", "one", "has", "had"
        }

        words = [word for word in words if len(word) > 2 and word not in stop_words]

        counter = Counter(words)

        return pd.DataFrame(counter.most_common(top_n), columns=["word", "count"])