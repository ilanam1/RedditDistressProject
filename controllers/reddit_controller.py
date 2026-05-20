import os
import pandas as pd

from services.reddit_selenium_service import RedditSeleniumService
from services.prediction_service import PredictionService
from views.console_view import ConsoleView


class RedditController:
    """
    Controller שמנהל את כל התהליך:
    Selenium -> CSV -> Model -> Predictions CSV
    """

    def __init__(self):
        self.view = ConsoleView()

    @staticmethod
    def reddit_items_to_dataframe(items) -> pd.DataFrame:
        rows = []

        # זמן האיסוף בפועל - חשוב לדאשבורד כדי להראות שהמידע עדכני
        scraped_at = pd.Timestamp.now()

        for item in items:
            rows.append({
                "item_id": item.item_id,
                "source_type": item.source_type,
                "subreddit": item.subreddit,
                "title": item.title,
                "text": item.text,
                "full_text": item.full_text(),
                "score": item.score,
                "num_comments": item.num_comments,
                "permalink": item.permalink,
                "scraped_at": scraped_at
            })

        return pd.DataFrame(rows)

    def collect_with_selenium(
            self,
            subreddits,
            total_limit=500,
            output_path="data/reddit_raw.csv"
    ):
        """
        אוסף פוסטים מ-Reddit בעזרת Selenium.
        """

        self.view.show_message("Starting Reddit collection with Selenium...")

        service = RedditSeleniumService(headless=False)

        try:
            items = service.collect_posts_and_comments(
                subreddits=subreddits,
                total_limit=total_limit,
                posts_per_subreddit=100,
                comments_per_post=0,
                delay_seconds=2.0
            )
        finally:
            service.close()

        df = self.reddit_items_to_dataframe(items)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        self.view.show_success(f"Saved {len(df)} rows to {output_path}")

        return df

    def predict_csv(
        self,
        input_path="data/reddit_raw.csv",
        output_path="data/reddit_predictions.csv"
    ):
        """
        טוען את קובץ Reddit שנאסף ומריץ עליו את המודל.
        """

        self.view.show_message("Loading Reddit CSV...")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")

        df = pd.read_csv(input_path)

        if "full_text" not in df.columns:
            raise ValueError("CSV must contain a full_text column.")

        self.view.show_message("Loading saved models...")

        predictor = PredictionService(
            binary_model_path="saved_models/best_binary_distress_model_hybrid.pkl",
            type_model_path="saved_models/best_distress_type_model_hybrid.pkl",
            keyword_rules_path="saved_models/hybrid_keyword_rules.pkl"
        )

        predictions = []

        self.view.show_message("Running predictions...")

        for index, row in df.iterrows():
            text = str(row["full_text"])

            prediction = predictor.predict_text(text)

            predictions.append({
                "is_distress": prediction["is_distress"],
                "distress_prediction": prediction["distress_prediction"],
                "distress_probability": prediction["distress_probability"],
                "predicted_type": prediction["predicted_type"],
                "type_confidence": prediction["type_confidence"],
                "reason": prediction["reason"]
            })

            if (index + 1) % 50 == 0:
                self.view.show_progress(index + 1, len(df))

        pred_df = pd.DataFrame(predictions)

        result_df = pd.concat(
            [df.reset_index(drop=True), pred_df.reset_index(drop=True)],
            axis=1
        )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

        self.view.show_success(f"Saved predictions to {output_path}")

        return result_df