import pandas as pd
from collections import Counter
import re


class DashboardMetricsService:
    """
    Service שאחראי על חישוב מדדים עבור הדאשבורד.
    כאן לא מציגים כלום למסך, אלא רק מחזירים נתונים מחושבים.
    """

    def __init__(self, predictions_path="data/reddit_predictions.csv"):
        self.predictions_path = predictions_path

    def load_predictions(self) -> pd.DataFrame:
        df = pd.read_csv(self.predictions_path)

        for date_col in ["scraped_at", "post_created_at"]:
            if date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        text_columns = [
            "item_id",
            "source_type",
            "subreddit",
            "author",
            "title",
            "text",
            "full_text",
            "distress_prediction",
            "predicted_type",
            "reason",
            "permalink"
        ]

        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)

        numeric_columns = [
            "score",
            "num_comments",
            "is_distress",
            "distress_probability",
            "type_confidence",
            "threshold_used"
        ]

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        if "author" not in df.columns:
            df["author"] = "unknown"

        if "predicted_type" in df.columns:
            df["predicted_type"] = (
                df["predicted_type"]
                .replace("", "unknown")
                .fillna("unknown")
            )

        if "distress_probability" in df.columns:
            df["risk_level"] = df.apply(self._risk_level_from_row, axis=1)
        else:
            df["risk_level"] = "Unknown"

        df["urgency_score"] = df.apply(self._calculate_urgency_score, axis=1)

        return df

    @staticmethod
    def _risk_level_from_row(row) -> str:
        """
        Risk level חכם יותר:
        - אם הפוסט Neutral, לא נסמן אותו High רק בגלל הסתברות פנימית.
        - Suicidal מקבל רמת סיכון גבוהה.
        - Depression מחושב בזהירות לפי הסתברות.
        """

        try:
            probability = float(row.get("distress_probability", 0))
        except Exception:
            return "Unknown"

        predicted_type = str(row.get("predicted_type", "")).lower()
        is_distress = int(row.get("is_distress", 0))

        if is_distress == 0 or predicted_type == "neutral":
            if probability >= 0.75:
                return "Medium"
            return "Low"

        if predicted_type == "suicidal":
            if probability >= 0.75:
                return "Very High"
            return "High"

        if predicted_type == "depression":
            if probability >= 0.90:
                return "High"
            if probability >= 0.70:
                return "Medium"
            return "Low"

        if probability >= 0.90:
            return "High"
        if probability >= 0.70:
            return "Medium"

        return "Low"

    @staticmethod
    def _shorten_text(value, max_chars=260) -> str:
        value = str(value)
        value = re.sub(r"\s+", " ", value).strip()

        if value.lower() == "nan":
            return ""

        if len(value) <= max_chars:
            return value

        return value[:max_chars] + "..."

    @staticmethod
    def _calculate_urgency_score(row) -> float:
        """
        ציון דחיפות שמבוסס על:
        - האם יש מצוקה בפועל
        - סוג הסיווג
        - הסתברות המודל
        - תגובות/ניקוד
        """

        probability = float(row.get("distress_probability", 0))
        predicted_type = str(row.get("predicted_type", "")).lower()
        is_distress = int(row.get("is_distress", 0))
        comments = float(row.get("num_comments", 0))
        score = float(row.get("score", 0))

        if is_distress == 0 or predicted_type == "neutral":
            return round(min(probability * 30, 35), 2)

        urgency = probability * 55

        if predicted_type == "suicidal":
            urgency += 35
        elif predicted_type == "depression":
            urgency += 12

        if comments >= 50:
            urgency += 6
        elif comments >= 10:
            urgency += 4
        elif comments == 0 and probability >= 0.75:
            urgency += 5

        if score >= 100:
            urgency += 4
        elif score < 2 and probability >= 0.75:
            urgency += 3

        return round(min(urgency, 100), 2)

    def get_kpis(self, df: pd.DataFrame) -> dict:
        total_posts = len(df)

        distress_count = int(df["is_distress"].sum()) if "is_distress" in df.columns else 0
        neutral_count = total_posts - distress_count

        distress_rate = round((distress_count / total_posts) * 100, 2) if total_posts > 0 else 0

        avg_distress_probability = round(df["distress_probability"].mean(), 3) \
            if "distress_probability" in df.columns and total_posts > 0 else 0

        high_risk_count = int(
            df[df["risk_level"].isin(["High", "Very High"])].shape[0]
        ) if "risk_level" in df.columns else 0

        urgent_count = int(
            df[df["urgency_score"] >= 70].shape[0]
        ) if "urgency_score" in df.columns else 0

        suicidal_count = int(
            df[df["predicted_type"].str.lower() == "suicidal"].shape[0]
        ) if "predicted_type" in df.columns else 0

        depression_count = int(
            df[df["predicted_type"].str.lower() == "depression"].shape[0]
        ) if "predicted_type" in df.columns else 0

        unique_authors = int(df["author"].replace("", "unknown").nunique()) \
            if "author" in df.columns else 0

        posts_with_no_comments = int(
            df[(df["num_comments"] == 0) & (df["is_distress"] == 1)].shape[0]
        ) if {"num_comments", "is_distress"}.issubset(df.columns) else 0

        return {
            "total_posts": total_posts,
            "distress_count": distress_count,
            "neutral_count": neutral_count,
            "distress_rate": distress_rate,
            "avg_distress_probability": avg_distress_probability,
            "high_risk_count": high_risk_count,
            "urgent_count": urgent_count,
            "suicidal_count": suicidal_count,
            "depression_count": depression_count,
            "unique_authors": unique_authors,
            "posts_with_no_comments": posts_with_no_comments
        }

    def get_text_quality_metrics(self, df: pd.DataFrame) -> dict:
        total_posts = len(df)

        if total_posts == 0:
            return {
                "posts_with_body": 0,
                "body_coverage_rate": 0,
                "avg_title_length": 0,
                "avg_body_length": 0,
                "avg_full_text_length": 0
            }

        avg_title_length = round(df["title"].astype(str).str.len().mean(), 2) \
            if "title" in df.columns else 0

        if "text" in df.columns:
            body_lengths = df["text"].astype(str).str.strip().str.len()
            posts_with_body = int((body_lengths > 20).sum())
            avg_body_length = round(body_lengths.mean(), 2)
        else:
            posts_with_body = 0
            avg_body_length = 0

        avg_full_text_length = round(df["full_text"].astype(str).str.len().mean(), 2) \
            if "full_text" in df.columns else 0

        body_coverage_rate = round((posts_with_body / total_posts) * 100, 2) if total_posts > 0 else 0

        return {
            "posts_with_body": posts_with_body,
            "body_coverage_rate": body_coverage_rate,
            "avg_title_length": avg_title_length,
            "avg_body_length": avg_body_length,
            "avg_full_text_length": avg_full_text_length
        }

    def get_type_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        if "predicted_type" not in df.columns:
            return pd.DataFrame(columns=["predicted_type", "count"])

        result = (
            df["predicted_type"]
            .fillna("unknown")
            .replace("", "unknown")
            .value_counts()
            .reset_index()
        )

        result.columns = ["predicted_type", "count"]
        return result

    def get_risk_level_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        if "risk_level" not in df.columns:
            return pd.DataFrame(columns=["risk_level", "count"])

        order = ["Low", "Medium", "High", "Very High", "Unknown"]

        result = (
            df["risk_level"]
            .value_counts()
            .reindex(order)
            .dropna()
            .reset_index()
        )

        result.columns = ["risk_level", "count"]
        return result

    def get_probability_buckets(self, df: pd.DataFrame) -> pd.DataFrame:
        if "distress_probability" not in df.columns:
            return pd.DataFrame(columns=["probability_range", "count"])

        temp = df.copy()

        bins = [0, 0.25, 0.50, 0.75, 1.0]
        labels = ["0%-25%", "25%-50%", "50%-75%", "75%-100%"]

        temp["probability_range"] = pd.cut(
            temp["distress_probability"],
            bins=bins,
            labels=labels,
            include_lowest=True
        )

        result = (
            temp["probability_range"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        result.columns = ["probability_range", "count"]
        return result

    def get_author_risk_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"author", "item_id", "is_distress", "distress_probability", "urgency_score"}

        if not required.issubset(df.columns):
            return pd.DataFrame()

        temp = df.copy()
        temp["author"] = temp["author"].replace("", "unknown")

        result = (
            temp.groupby("author")
            .agg(
                posts_count=("item_id", "count"),
                distress_posts=("is_distress", "sum"),
                avg_probability=("distress_probability", "mean"),
                max_probability=("distress_probability", "max"),
                avg_urgency=("urgency_score", "mean")
            )
            .reset_index()
        )

        result["distress_rate"] = round((result["distress_posts"] / result["posts_count"]) * 100, 2)
        result["avg_probability"] = result["avg_probability"].round(3)
        result["max_probability"] = result["max_probability"].round(3)
        result["avg_urgency"] = result["avg_urgency"].round(2)

        return result.sort_values(
            ["avg_urgency", "max_probability", "posts_count"],
            ascending=False
        )

    def get_author_segments(self, df: pd.DataFrame) -> pd.DataFrame:
        author_summary = self.get_author_risk_summary(df)

        if author_summary.empty:
            return pd.DataFrame(columns=["segment", "count"])

        def segment(row):
            if row["posts_count"] >= 2 and row["avg_urgency"] >= 70:
                return "Repeated high-risk authors"
            if row["max_probability"] >= 0.85:
                return "One high-confidence post"
            if row["distress_posts"] > 0:
                return "At least one distress post"
            return "No distress detected"

        author_summary["segment"] = author_summary.apply(segment, axis=1)

        result = (
            author_summary["segment"]
            .value_counts()
            .reset_index()
        )

        result.columns = ["segment", "count"]
        return result

    def get_post_freshness_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        if "post_created_at" not in df.columns:
            return pd.DataFrame(columns=["freshness_bucket", "count"])

        temp = df.dropna(subset=["post_created_at"]).copy()

        if temp.empty:
            return pd.DataFrame(columns=["freshness_bucket", "count"])

        now = pd.Timestamp.now()
        temp["post_age_hours"] = (now - temp["post_created_at"]).dt.total_seconds() / 3600

        def bucket(hours):
            if hours <= 1:
                return "Last hour"
            if hours <= 6:
                return "1-6 hours"
            if hours <= 24:
                return "6-24 hours"
            if hours <= 72:
                return "1-3 days"
            return "Older than 3 days"

        temp["freshness_bucket"] = temp["post_age_hours"].apply(bucket)

        order = ["Last hour", "1-6 hours", "6-24 hours", "1-3 days", "Older than 3 days"]

        result = (
            temp["freshness_bucket"]
            .value_counts()
            .reindex(order)
            .dropna()
            .reset_index()
        )

        result.columns = ["freshness_bucket", "count"]
        return result

    def get_risk_by_post_hour(self, df: pd.DataFrame) -> pd.DataFrame:
        if "post_created_at" not in df.columns:
            return pd.DataFrame(columns=["post_hour", "avg_probability", "posts_count"])

        temp = df.dropna(subset=["post_created_at"]).copy()

        if temp.empty:
            return pd.DataFrame(columns=["post_hour", "avg_probability", "posts_count"])

        temp["post_hour"] = temp["post_created_at"].dt.hour

        result = (
            temp.groupby("post_hour")
            .agg(
                avg_probability=("distress_probability", "mean"),
                posts_count=("item_id", "count"),
                urgent_posts=("urgency_score", lambda x: int((x >= 70).sum()))
            )
            .reset_index()
        )

        result["avg_probability"] = result["avg_probability"].round(3)

        return result.sort_values("post_hour")

    def get_engagement_response_gap(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {
            "title",
            "subreddit",
            "author",
            "predicted_type",
            "distress_probability",
            "num_comments",
            "score",
            "urgency_score"
        }

        if not required.issubset(df.columns):
            return pd.DataFrame()

        temp = df.copy()

        temp["response_gap"] = temp.apply(
            lambda row: "High risk / low response"
            if row["urgency_score"] >= 70 and row["num_comments"] <= 3
            else "Normal response",
            axis=1
        )

        temp["title_preview"] = temp["title"].apply(
            lambda value: self._shorten_text(value, max_chars=90)
        )

        return temp[
            [
                "subreddit",
                "author",
                "title_preview",
                "predicted_type",
                "risk_level",
                "distress_probability",
                "num_comments",
                "score",
                "urgency_score",
                "response_gap"
            ]
        ]

    def get_urgency_queue(self, df: pd.DataFrame, limit=12) -> pd.DataFrame:
        if "urgency_score" not in df.columns:
            return pd.DataFrame()

        temp = df.copy()

        if "text" in temp.columns:
            temp["text_preview"] = temp["text"].apply(
                lambda value: self._shorten_text(value, max_chars=220)
            )

        if "full_text" in temp.columns:
            temp["full_text_preview"] = temp["full_text"].apply(
                lambda value: self._shorten_text(value, max_chars=280)
            )

        columns_to_show = [
            "urgency_score",
            "risk_level",
            "subreddit",
            "author",
            "title",
            "full_text_preview",
            "predicted_type",
            "distress_probability",
            "type_confidence",
            "threshold_used",
            "num_comments",
            "score",
            "reason",
            "permalink",
            "post_created_at"
        ]

        available_columns = [col for col in columns_to_show if col in temp.columns]

        return (
            temp.sort_values("urgency_score", ascending=False)
            .head(limit)[available_columns]
        )

    def get_reason_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        if "reason" not in df.columns:
            return pd.DataFrame(columns=["reason", "count"])

        result = (
            df["reason"]
            .fillna("unknown")
            .replace("", "unknown")
            .value_counts()
            .reset_index()
        )

        result.columns = ["reason", "count"]
        return result

    def get_common_words(self, df: pd.DataFrame, top_n=25) -> pd.DataFrame:
        if "full_text" not in df.columns:
            return pd.DataFrame(columns=["word", "count"])

        distress_df = df[df["is_distress"] == 1] if "is_distress" in df.columns else df

        if distress_df.empty:
            return pd.DataFrame(columns=["word", "count"])

        text = " ".join(distress_df["full_text"].dropna().astype(str)).lower()

        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        words = text.split()

        stop_words = {
            "the", "and", "for", "that", "this", "with", "you", "are", "was",
            "but", "have", "not", "they", "from", "just", "like", "what",
            "when", "how", "why", "can", "all", "out", "get", "got", "about",
            "would", "there", "their", "your", "our", "his", "her", "she",
            "him", "them", "been", "were", "will", "one", "has", "had",
            "too", "very", "really", "also", "because", "into", "than",
            "then", "over", "more", "most", "some", "any", "every", "did",
            "does", "doing", "make", "made", "much", "many", "even",
            "reddit", "post", "people", "someone", "something", "anything"
        }

        words = [
            word for word in words
            if len(word) > 2 and word not in stop_words
        ]

        counter = Counter(words)

        return pd.DataFrame(counter.most_common(top_n), columns=["word", "count"])

    def get_wordcloud_text(self, df: pd.DataFrame) -> str:
        if "full_text" not in df.columns:
            return ""

        if "is_distress" in df.columns:
            distress_df = df[df["is_distress"] == 1]
        else:
            distress_df = df

        if distress_df.empty:
            return ""

        text = " ".join(
            distress_df["full_text"]
            .dropna()
            .astype(str)
        ).lower()

        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        words = text.split()

        stop_words = {
            "the", "and", "for", "that", "this", "with", "you", "are", "was",
            "but", "have", "not", "they", "from", "just", "like", "what",
            "when", "how", "why", "can", "all", "out", "get", "got", "about",
            "would", "there", "their", "your", "our", "his", "her", "she",
            "him", "them", "been", "were", "will", "one", "has", "had",
            "too", "very", "really", "also", "because", "into", "than",
            "then", "over", "more", "most", "some", "any", "every", "did",
            "does", "doing", "make", "made", "much", "many", "even",
            "im", "ive", "dont", "cant", "didnt", "doesnt", "isnt", "wasnt",
            "reddit", "post", "people", "someone", "something", "anything"
        }

        filtered_words = [
            word for word in words
            if len(word) > 2 and word not in stop_words
        ]

        return " ".join(filtered_words)