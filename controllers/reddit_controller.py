import os
import pandas as pd

from services.reddit_selenium_service import RedditSeleniumService
from services.prediction_service import PredictionService
from views.console_view import ConsoleView


class RedditController:
    """
    Controller שמנהל את כל התהליך:
    Selenium -> CSV -> Deep Learning Model -> Predictions CSV
    """

    def __init__(self):
        self.view = ConsoleView()

    @staticmethod
    def reddit_items_to_dataframe(items) -> pd.DataFrame:
        rows = []

        # זמן האיסוף בפועל - זה רק מתי אנחנו אספנו את הנתון
        scraped_at = pd.Timestamp.now()

        for item in items:
            # המרה בטוחה של זמן פרסום הפוסט
            post_created_at = pd.to_datetime(
                item.post_created_at,
                errors="coerce",
                utc=True
            )

            # הסרת timezone כדי שה-CSV וה-Pandas יעבדו חלק
            if pd.notna(post_created_at):
                post_created_at = post_created_at.tz_convert(None)

            rows.append({
                "item_id": item.item_id,
                "source_type": item.source_type,
                "subreddit": item.subreddit,
                "author": item.author if item.author else "unknown",
                "title": item.title,
                "text": item.text,
                "full_text": item.full_text(),
                "score": item.score,
                "num_comments": item.num_comments,
                "permalink": item.permalink,
                "post_created_at": post_created_at,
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
        טוען את קובץ Reddit שנאסף ומריץ עליו את מודלי ה-Deep Learning החדשים.
        """

        self.view.show_message("Loading Reddit CSV...")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")

        df = pd.read_csv(input_path)

        if "full_text" not in df.columns:
            raise ValueError("CSV must contain a full_text column.")

        self.view.show_message("Loading Deep Learning models...")

        predictor = PredictionService(
            binary_model_path="saved_models/best_binary_distress_model_dl.keras",
            type_model_path="saved_models/best_distress_type_model_dl.keras",
            tokenizer_path="saved_models/dl_tokenizer.pkl",
            max_len=250,
            distress_threshold=0.5,
            type_threshold=0.5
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