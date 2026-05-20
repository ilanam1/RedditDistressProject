import streamlit as st
import plotly.express as px


class DashboardView:
    """
    View של הדאשבורד.
    אחראי רק על הצגה למסך.
    """

    @staticmethod
    def setup_page():
        st.set_page_config(
            page_title="Reddit Distress Detection Dashboard",
            page_icon="🧠",
            layout="wide"
        )

        st.title("🧠 Reddit Distress Detection Dashboard")
        st.write(
            "Dashboard for collecting recent Reddit posts and classifying them "
            "as Neutral, Depression-related, or Suicidal-risk-related distress."
        )

    @staticmethod
    def show_sidebar():
        st.sidebar.header("⚙️ Collection Settings")

        subreddits_text = st.sidebar.text_input(
            "Subreddits to collect from",
            value="AskReddit"
        )

        total_limit = st.sidebar.slider(
            "Number of posts to collect",
            min_value=5,
            max_value=100,
            value=20,
            step=5
        )

        subreddits = [
            item.strip()
            for item in subreddits_text.split(",")
            if item.strip()
        ]

        return subreddits, total_limit

    @staticmethod
    def show_kpis(kpis: dict):
        col1, col2, col3, col4, col5 = st.columns(5)

        col1.metric("Total Posts", kpis["total_posts"])
        col2.metric("Distress Posts", kpis["distress_count"])
        col3.metric("Neutral Posts", kpis["neutral_count"])
        col4.metric("Distress Rate", f'{kpis["distress_rate"]}%')
        col5.metric("Avg. Distress Probability", kpis["avg_distress_probability"])

    @staticmethod
    def show_charts(data: dict):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Prediction Type Distribution")

            type_df = data["type_distribution"]

            if not type_df.empty:
                fig = px.pie(
                    type_df,
                    names="predicted_type",
                    values="count",
                    hole=0.45
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No prediction type data available.")

        with col2:
            st.subheader("Posts by Subreddit")

            subreddit_df = data["subreddit_distribution"]

            if not subreddit_df.empty:
                fig = px.bar(
                    subreddit_df,
                    x="subreddit",
                    y="count",
                    text="count"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No subreddit data available.")

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Distress Rate by Subreddit")

            distress_by_subreddit = data["distress_by_subreddit"]

            if not distress_by_subreddit.empty:
                fig = px.bar(
                    distress_by_subreddit,
                    x="subreddit",
                    y="distress_rate",
                    text="distress_rate"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No distress by subreddit data available.")

        with col4:
            st.subheader("Model Decision Reasons")

            reason_df = data["reason_distribution"]

            if not reason_df.empty:
                fig = px.bar(
                    reason_df,
                    x="reason",
                    y="count",
                    text="count"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No reason data available.")

        st.subheader("Recent Collection Activity")

        recent_df = data["recent_activity"]

        if not recent_df.empty:
            fig = px.line(
                recent_df,
                x="scraped_hour",
                y="count",
                markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No recent activity data available yet.")

        st.subheader("Common Words in Distress-Detected Posts")

        common_words_df = data["common_words"]

        if not common_words_df.empty:
            fig = px.bar(
                common_words_df,
                x="word",
                y="count",
                text="count"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No common words data available.")

    @staticmethod
    def show_top_posts(top_posts_df):
        st.subheader("Top Posts by Distress Probability")

        if top_posts_df.empty:
            st.info("No posts available.")
            return

        st.dataframe(
            top_posts_df,
            use_container_width=True,
            hide_index=True
        )

    @staticmethod
    def show_raw_data(df):
        with st.expander("Show Raw Prediction Data"):
            st.dataframe(df, use_container_width=True, hide_index=True)