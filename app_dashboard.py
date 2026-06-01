import streamlit as st

from controllers.dashboard_controller import DashboardController
from views.dashboard_view import DashboardView


def main():
    view = DashboardView()
    controller = DashboardController()

    view.setup_page()

    subreddits, total_limit = view.show_sidebar()

    st.sidebar.markdown("---")

    collect_button = st.sidebar.button("🚀 Collect Recent Reddit Posts & Predict")

    if collect_button:
        if not subreddits:
            st.error("Please enter at least one subreddit.")
            return

        with st.spinner("Collecting recent Reddit posts and running predictions..."):
            try:
                controller.collect_and_predict(
                    subreddits=subreddits,
                    total_limit=total_limit
                )

                st.success("Collection and prediction completed successfully.")

            except Exception as e:
                st.error(f"Error while running the pipeline: {e}")
                return

    if controller.has_predictions_file():
        data = controller.load_dashboard_data()

        view.show_kpis(data["kpis"])

        st.markdown("---")

        view.show_text_quality(data["text_quality"])

        st.markdown("---")

        view.show_charts(data)

        st.markdown("---")

        view.show_wordcloud(data["wordcloud_text"])

        st.markdown("---")

        view.show_urgency_queue(data["urgency_queue"])

        st.markdown("---")

        view.show_raw_data(data["df"])

    else:
        st.info(
            "No predictions file found yet. "
            "Use the button on the left to collect Reddit posts and run the model."
        )


if __name__ == "__main__":
    main()