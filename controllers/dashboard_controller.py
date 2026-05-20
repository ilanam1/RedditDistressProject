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
        """
        בדיקה האם כבר קיים קובץ חיזויים.
        """
        return os.path.exists(path)

    def load_dashboard_data(self) -> dict:
        """
        טוען את כל הנתונים הדרושים לדאשבורד.
        """
        df = self.metrics_service.load_predictions()

        return {
            "df": df,
            "kpis": self.metrics_service.get_kpis(df),
            "type_distribution": self.metrics_service.get_type_distribution(df),
            "subreddit_distribution": self.metrics_service.get_subreddit_distribution(df),
            "distress_by_subreddit": self.metrics_service.get_distress_by_subreddit(df),
            "top_risky_posts": self.metrics_service.get_top_risky_posts(df),
            "reason_distribution": self.metrics_service.get_reason_distribution(df),
            "recent_activity": self.metrics_service.get_recent_activity(df),
            "common_words": self.metrics_service.get_common_words(df)
        }