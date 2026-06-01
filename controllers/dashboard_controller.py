import os
import pandas as pd

from controllers.reddit_controller import RedditController
from services.dashboard_metrics_service import DashboardMetricsService


class DashboardController:
    """
    Controller של הדאשבורד.
    אחראי על הפעלת איסוף, הפעלת חיזוי, וטעינת מדדים.
    """

    def __init__(self):
        self.reddit_controller = RedditController()
        self.metrics_service = DashboardMetricsService()

    def collect_and_predict(
        self,
        subreddits,
        total_limit,
        raw_output_path="data/reddit_raw.csv",
        predictions_output_path="data/reddit_predictions.csv"
    ) -> pd.DataFrame:
        """
        מריץ את כל התהליך:
        1. איסוף פוסטים
        2. שמירת CSV
        3. חיזוי
        4. שמירת תוצאות
        """

        self.reddit_controller.collect_with_selenium(
            subreddits=subreddits,
            total_limit=total_limit,
            output_path=raw_output_path
        )

        result_df = self.reddit_controller.predict_csv(
            input_path=raw_output_path,
            output_path=predictions_output_path
        )

        return result_df

    def has_predictions_file(self, path="data/reddit_predictions.csv") -> bool:
        return os.path.exists(path)

    def load_dashboard_data(self) -> dict:
        df = self.metrics_service.load_predictions()

        return {
            "df": df,
            "kpis": self.metrics_service.get_kpis(df),
            "text_quality": self.metrics_service.get_text_quality_metrics(df),
            "type_distribution": self.metrics_service.get_type_distribution(df),
            "risk_level_distribution": self.metrics_service.get_risk_level_distribution(df),
            "probability_buckets": self.metrics_service.get_probability_buckets(df),
            "author_risk_summary": self.metrics_service.get_author_risk_summary(df),
            "author_segments": self.metrics_service.get_author_segments(df),
            "post_freshness_distribution": self.metrics_service.get_post_freshness_distribution(df),
            "risk_by_post_hour": self.metrics_service.get_risk_by_post_hour(df),
            "engagement_response_gap": self.metrics_service.get_engagement_response_gap(df),
            "urgency_queue": self.metrics_service.get_urgency_queue(df),
            "reason_distribution": self.metrics_service.get_reason_distribution(df),
            "common_words": self.metrics_service.get_common_words(df),
            "wordcloud_text": self.metrics_service.get_wordcloud_text(df),
        }