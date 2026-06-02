import streamlit as st

from controllers.dashboard_controller import DashboardController
from views.dashboard_view import DashboardView
from services.task_store import TaskStore


def main():
    view = DashboardView()
    controller = DashboardController()

    # רשימת המעקב — נטענת מהקובץ אם קיים, נשמרת בין הפעלות
    task_store = TaskStore("follow_up_tasks.json")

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

        # פריסה מאורגנת בטאבים — KPIs למעלה, השאר מחולק ללשוניות
        view.show_dashboard(data, task_store=task_store)

    else:
        st.info(
            "No predictions file found yet. "
            "Use the button on the left to collect Reddit posts and run the model."
        )


if __name__ == "__main__":
    main()