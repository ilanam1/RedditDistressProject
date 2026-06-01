import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud


class DashboardView:
    """
    View של הדאשבורד.
    אחראי רק על הצגה למסך.
    """
    @staticmethod
    def show_wordcloud(wordcloud_text: str):
        """
        מציג ענן מילים עבור הפוסטים שסווגו כמצוקה.
        """

        st.markdown('<div class="section-title">☁️ Distress Word Cloud</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="info-box">
                The word cloud highlights frequent terms that appear in posts classified as distress.
                It helps identify repeating emotional patterns and common topics in risky posts.
            </div>
            """,
            unsafe_allow_html=True
        )

        if not wordcloud_text or len(wordcloud_text.strip()) < 5:
            st.info("Not enough distress-related text to generate a word cloud yet.")
            return

        wordcloud = WordCloud(
            width=1200,
            height=500,
            background_color="white",
            max_words=120,
            collocations=False
        ).generate(wordcloud_text)

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)
    @staticmethod
    def setup_page():
        st.set_page_config(
            page_title="Reddit Distress Detection Dashboard",
            page_icon="🧠",
            layout="wide"
        )

        st.markdown(
            """
            <style>
                .block-container {
                    padding-top: 2rem;
                    padding-bottom: 2rem;
                }

                .hero-box {
                    background: linear-gradient(135deg, #111827 0%, #1f2937 45%, #4c1d95 100%);
                    padding: 30px 34px;
                    border-radius: 24px;
                    color: white;
                    margin-bottom: 26px;
                    box-shadow: 0 16px 38px rgba(17, 24, 39, 0.22);
                }

                .hero-title {
                    font-size: 38px;
                    font-weight: 900;
                    margin-bottom: 8px;
                }

                .hero-subtitle {
                    font-size: 17px;
                    color: #d1d5db;
                    line-height: 1.6;
                    max-width: 1150px;
                }

                .kpi-card {
                    background: white;
                    padding: 20px 22px;
                    border-radius: 18px;
                    border: 1px solid #e5e7eb;
                    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
                    min-height: 126px;
                }

                .kpi-label {
                    font-size: 14px;
                    color: #6b7280;
                    margin-bottom: 8px;
                    font-weight: 700;
                }

                .kpi-value {
                    font-size: 31px;
                    color: #111827;
                    font-weight: 900;
                    margin-bottom: 4px;
                }

                .kpi-help {
                    font-size: 13px;
                    color: #9ca3af;
                }

                .section-title {
                    font-size: 24px;
                    font-weight: 900;
                    color: #111827;
                    margin-top: 20px;
                    margin-bottom: 12px;
                }

                .info-box {
                    background: #ffffff;
                    border-left: 5px solid #7c3aed;
                    padding: 16px 18px;
                    border-radius: 14px;
                    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
                    margin-bottom: 18px;
                    color: #374151;
                    line-height: 1.55;
                }

                .post-card {
                    background: white;
                    padding: 18px 20px;
                    border-radius: 18px;
                    border: 1px solid #e5e7eb;
                    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
                    margin-bottom: 14px;
                }

                .post-title {
                    font-size: 18px;
                    font-weight: 900;
                    color: #111827;
                    margin-bottom: 8px;
                }

                .post-meta {
                    color: #6b7280;
                    font-size: 13px;
                    margin-bottom: 10px;
                }

                .post-text {
                    color: #374151;
                    font-size: 14px;
                    line-height: 1.6;
                }

                .risk-tag {
                    display: inline-block;
                    padding: 4px 10px;
                    border-radius: 999px;
                    background: #fee2e2;
                    color: #991b1b;
                    font-weight: 800;
                    font-size: 12px;
                    margin-left: 8px;
                }
            </style>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="hero-box">
                <div class="hero-title">🧠 Reddit Distress Intelligence Dashboard</div>
                <div class="hero-subtitle">
                    A practical monitoring dashboard for identifying distress signals in Reddit posts.
                    The dashboard focuses on <b>urgent posts</b>, <b>user-level patterns</b>,
                    <b>freshness of posts</b>, <b>response gaps</b>, and <b>model confidence</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    @staticmethod
    def show_sidebar():
        st.sidebar.header("⚙️ Collection Settings")

        st.sidebar.markdown(
            """
            Choose subreddits and number of recent posts to collect.
            Prefer communities where posts include real body text, not only short titles.
            """
        )

        subreddits_text = st.sidebar.text_input(
            "Subreddits to collect from",
            value="AskReddit, school, work, mentalhealth"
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
    def _kpi_card(label, value, help_text):
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-help">{help_text}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    def show_kpis(self, kpis: dict):
        st.markdown('<div class="section-title">📌 Operational Overview</div>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            self._kpi_card("Total Posts", kpis.get("total_posts", 0), "Collected Reddit posts")

        with col2:
            self._kpi_card("Distress Rate", f'{kpis.get("distress_rate", 0)}%', "Share classified as distress")

        with col3:
            self._kpi_card("Urgent Posts", kpis.get("urgent_count", 0), "Urgency score above 70")

        with col4:
            self._kpi_card("Unique Authors", kpis.get("unique_authors", 0), "Different Reddit authors")

        st.markdown("<br>", unsafe_allow_html=True)

        col5, col6, col7, col8 = st.columns(4)

        with col5:
            self._kpi_card("High Risk", kpis.get("high_risk_count", 0), "High / very high probability")

        with col6:
            self._kpi_card("Depression", kpis.get("depression_count", 0), "Depression-related posts")

        with col7:
            self._kpi_card("Suicidal Risk", kpis.get("suicidal_count", 0), "Suicidal-risk-related posts")

        with col8:
            self._kpi_card("No Response", kpis.get("posts_with_no_comments", 0), "Distress posts with no comments")

    @staticmethod
    def show_text_quality(text_quality: dict):
        st.markdown('<div class="section-title">📝 Data Quality Check</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="info-box">
                This section checks whether the model received real post body text or only short titles.
                This is important because title-only classification can create many false positives.
            </div>
            """,
            unsafe_allow_html=True
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Posts With Body Text", text_quality.get("posts_with_body", 0))
        col2.metric("Body Coverage", f'{text_quality.get("body_coverage_rate", 0)}%')
        col3.metric("Avg. Title Length", text_quality.get("avg_title_length", 0))
        col4.metric("Avg. Body Length", text_quality.get("avg_body_length", 0))

    @staticmethod
    def show_charts(data: dict):
        st.markdown('<div class="section-title">🎯 Risk & Model Confidence</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            type_df = data["type_distribution"]

            if not type_df.empty:
                fig = px.pie(
                    type_df,
                    names="predicted_type",
                    values="count",
                    hole=0.55,
                    title="Prediction Type Distribution"
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label"
                )

                fig.update_layout(height=420, margin=dict(l=20, r=20, t=60, b=20))

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No prediction type data available.")

        with col2:
            risk_df = data["risk_level_distribution"]

            if not risk_df.empty:
                fig = px.bar(
                    risk_df,
                    x="risk_level",
                    y="count",
                    text="count",
                    title="Risk Level Distribution"
                )

                fig.update_traces(textposition="outside")
                fig.update_layout(
                    height=420,
                    xaxis_title="Risk Level",
                    yaxis_title="Number of Posts",
                    margin=dict(l=20, r=20, t=60, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No risk level data available.")

        st.markdown('<div class="section-title">👤 User-Level Signals</div>', unsafe_allow_html=True)

        col3, col4 = st.columns(2)

        with col3:
            author_segments = data["author_segments"]

            if not author_segments.empty:
                fig = px.bar(
                    author_segments,
                    x="segment",
                    y="count",
                    text="count",
                    title="Author Risk Segments"
                )

                fig.update_traces(textposition="outside")
                fig.update_layout(
                    height=430,
                    xaxis_title="Author Segment",
                    yaxis_title="Number of Authors",
                    margin=dict(l=20, r=20, t=60, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No author segment data available.")

        with col4:
            author_summary = data["author_risk_summary"]

            if not author_summary.empty:
                top_authors = author_summary.head(10)

                fig = px.bar(
                    top_authors,
                    x="author",
                    y="avg_urgency",
                    text="avg_urgency",
                    hover_data=[
                        "posts_count",
                        "distress_posts",
                        "distress_rate",
                        "max_probability"
                    ],
                    title="Top Authors by Average Urgency"
                )

                fig.update_traces(textposition="outside")
                fig.update_layout(
                    height=430,
                    xaxis_title="Author",
                    yaxis_title="Average Urgency Score",
                    margin=dict(l=20, r=20, t=60, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No author risk data available.")

        st.markdown('<div class="section-title">⏱️ Useful Time Analysis</div>', unsafe_allow_html=True)

        col5, col6 = st.columns(2)

        with col5:
            freshness_df = data["post_freshness_distribution"]

            if not freshness_df.empty:
                fig = px.bar(
                    freshness_df,
                    x="freshness_bucket",
                    y="count",
                    text="count",
                    title="Post Freshness Distribution"
                )

                fig.update_traces(textposition="outside")
                fig.update_layout(
                    height=420,
                    xaxis_title="Post Age",
                    yaxis_title="Number of Posts",
                    margin=dict(l=20, r=20, t=60, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info(
                    "No post creation time was collected yet. "
                    "If Reddit blocks the timestamp, this chart will stay empty."
                )

        with col6:
            risk_by_hour = data["risk_by_post_hour"]

            if not risk_by_hour.empty:
                fig = px.line(
                    risk_by_hour,
                    x="post_hour",
                    y="avg_probability",
                    markers=True,
                    hover_data=["posts_count", "urgent_posts"],
                    title="Average Risk by Post Publishing Hour"
                )

                fig.update_layout(
                    height=420,
                    xaxis_title="Publishing Hour",
                    yaxis_title="Average Distress Probability",
                    margin=dict(l=20, r=20, t=60, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No publishing hour data available.")

        st.markdown('<div class="section-title">💬 Response Gap Analysis</div>', unsafe_allow_html=True)

        response_gap_df = data["engagement_response_gap"]

        if not response_gap_df.empty:
            fig = px.scatter(
                response_gap_df,
                x="num_comments",
                y="distress_probability",
                size="urgency_score",
                color="response_gap",
                hover_data=[
                    "subreddit",
                    "author",
                    "title_preview",
                    "predicted_type",
                    "risk_level",
                    "score"
                ],
                title="High-Risk Posts vs Community Response"
            )

            fig.update_layout(
                height=500,
                xaxis_title="Number of Comments",
                yaxis_title="Distress Probability",
                margin=dict(l=20, r=20, t=60, b=20)
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No response gap data available.")

        st.markdown('<div class="section-title">🔎 Common Words in Distress-Detected Posts</div>', unsafe_allow_html=True)

        common_words_df = data["common_words"]

        if not common_words_df.empty:
            fig = px.bar(
                common_words_df,
                x="word",
                y="count",
                text="count",
                title="Most Common Words in Posts Classified as Distress"
            )

            fig.update_traces(textposition="outside")
            fig.update_layout(
                height=430,
                xaxis_title="Word",
                yaxis_title="Count",
                margin=dict(l=20, r=20, t=60, b=20)
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No common words data available.")

    @staticmethod
    def show_urgency_queue(urgency_queue_df):
        st.markdown('<div class="section-title">🚨 Urgency Queue</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="info-box">
                This table is more useful than sorting by probability only.
                It combines model probability, predicted type, comments, score, and response gap
                into a single urgency score.
            </div>
            """,
            unsafe_allow_html=True
        )

        if urgency_queue_df.empty:
            st.info("No urgent posts available.")
            return

        for _, row in urgency_queue_df.head(6).iterrows():
            title = row.get("title", "")
            subreddit = row.get("subreddit", "")
            author = row.get("author", "unknown")
            predicted_type = row.get("predicted_type", "")
            risk_level = row.get("risk_level", "")
            probability = row.get("distress_probability", 0)
            urgency_score = row.get("urgency_score", 0)
            reason = row.get("reason", "")
            text_preview = row.get("full_text_preview", "")
            comments = row.get("num_comments", 0)
            score = row.get("score", 0)
            permalink = row.get("permalink", "")

            st.markdown(
                f"""
                <div class="post-card">
                    <div class="post-title">
                        {title}
                        <span class="risk-tag">{risk_level}</span>
                    </div>
                    <div class="post-meta">
                        Subreddit: <b>{subreddit}</b> |
                        Author: <b>{author}</b> |
                        Type: <b>{predicted_type}</b> |
                        Probability: <b>{round(float(probability), 3)}</b> |
                        Urgency: <b>{urgency_score}</b> |
                        Comments: <b>{comments}</b> |
                        Score: <b>{score}</b>
                    </div>
                    <div class="post-text">
                        {text_preview}
                    </div>
                    <div class="post-meta" style="margin-top: 10px;">
                        Decision reason: <b>{reason}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if permalink:
                st.link_button("Open Reddit Post", permalink)

        with st.expander("Show full urgency queue table"):
            st.dataframe(
                urgency_queue_df,
                use_container_width=True,
                hide_index=True
            )

    @staticmethod
    def show_raw_data(df):
        st.markdown('<div class="section-title">🗂️ Raw Prediction Data</div>', unsafe_allow_html=True)

        with st.expander("Show Raw Prediction Data"):
            st.dataframe(df, use_container_width=True, hide_index=True)