from controllers.reddit_controller import RedditController


def main():
    controller = RedditController()

    subreddits = [
        "AskReddit"
    ]

    controller.collect_with_selenium(
        subreddits=subreddits,
        total_limit=20,
        output_path="data/reddit_raw.csv"
    )

    controller.predict_csv(
        input_path="data/reddit_raw.csv",
        output_path="data/reddit_predictions.csv"
    )


if __name__ == "__main__":
    main()