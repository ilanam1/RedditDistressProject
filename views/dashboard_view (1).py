import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from datetime import datetime, timezone
import html as _html


def esc(value):
    """מנקה ערך טקסט לפני הזרקה ל-HTML, כדי שתווים מיוחדים לא ישברו את הרינדור."""
    if value is None:
        return ""
    return _html.escape(str(value))


# ---------- עזר: עיבוד זמן ----------
def humanize_age(created_utc):
    """
    מקבל timestamp (שניות UTC) או datetime ומחזיר מחרוזת 'לפני X'.
    מחזיר None אם אין נתון זמן תקין.
    """
    if created_utc is None:
        return None
    try:
        if isinstance(created_utc, (int, float)):
            dt = datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
        elif isinstance(created_utc, datetime):
            dt = created_utc if created_utc.tzinfo else created_utc.replace(tzinfo=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(created_utc))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None

    delta = datetime.now(timezone.utc) - dt
    secs = delta.total_seconds()
    if secs < 0:
        return "just now"
    if secs < 3600:
        m = int(secs // 60)
        return f"{m} min ago" if m else "just now"
    if secs < 86400:
        h = int(secs // 3600)
        return f"{h} hour{'s' if h != 1 else ''} ago"
    d = int(secs // 86400)
    if d < 30:
        return f"{d} day{'s' if d != 1 else ''} ago"
    mo = d // 30
    return f"{mo} month{'s' if mo != 1 else ''} ago"


def format_post_time(created_utc):
    """מחזיר (timestamp קריא, גיל יחסי) או (None, None)."""
    if created_utc is None:
        return None, None
    try:
        if isinstance(created_utc, (int, float)):
            dt = datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
        elif isinstance(created_utc, datetime):
            dt = created_utc
        else:
            dt = datetime.fromisoformat(str(created_utc))
        return dt.strftime("%Y-%m-%d %H:%M UTC"), humanize_age(created_utc)
    except Exception:
        return None, None


# ---------- צבעי חומרה ----------
RISK_COLORS = {
    "very high": "#dc2626",
    "high": "#ea580c",
    "medium": "#d97706",
    "low": "#16a34a",
    "very low": "#16a34a",
}

def risk_color(level: str) -> str:
    return RISK_COLORS.get(str(level).strip().lower(), "#6b7280")


class DashboardView:
    """
    View של הדאשבורד — אחראי רק על הצגה.
    שומר על אותו data contract של הגרסה הקודמת (אותם מפתחות),
    כדי שיישאר תואם ל-Controller הקיים. שדה הזמן 'created_utc'
    (אם קיים) מנוצל לתצוגת זמן; אם אין — פשוט לא מוצג.
    """

    # ================= הגדרות עמוד + עיצוב =================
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
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');

                html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

                .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }

                .hero-box {
                    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #4c1d95 100%);
                    padding: 32px 36px; border-radius: 22px; color: white;
                    margin-bottom: 26px; box-shadow: 0 20px 45px rgba(15,23,42,0.28);
                    position: relative; overflow: hidden;
                }
                .hero-box::after {
                    content:""; position:absolute; right:-40px; top:-40px;
                    width:220px; height:220px; border-radius:50%;
                    background: radial-gradient(circle, rgba(124,58,237,0.45), transparent 70%);
                }
                .hero-title { font-size: 36px; font-weight: 900; margin-bottom: 8px; letter-spacing:-0.5px; }
                .hero-subtitle { font-size: 16px; color: #cbd5e1; line-height: 1.6; max-width: 1100px; }
                .hero-badges { margin-top:16px; }
                .hero-badge {
                    display:inline-block; background: rgba(255,255,255,0.12);
                    border:1px solid rgba(255,255,255,0.18); padding:5px 13px;
                    border-radius:999px; font-size:12.5px; font-weight:700; margin-right:8px; color:#e9d5ff;
                }

                .kpi-card {
                    background: white; padding: 18px 20px; border-radius: 16px;
                    border: 1px solid #e5e7eb; border-top: 4px solid #7c3aed;
                    box-shadow: 0 6px 18px rgba(15,23,42,0.06);
                    min-height: 118px; transition: transform .15s ease, box-shadow .15s ease;
                }
                .kpi-card:hover { transform: translateY(-3px); box-shadow: 0 12px 28px rgba(15,23,42,0.12); }
                .kpi-label { font-size: 13px; color: #6b7280; margin-bottom: 6px; font-weight: 700;
                             text-transform: uppercase; letter-spacing: .4px; }
                .kpi-value { font-size: 30px; color: #0f172a; font-weight: 900; margin-bottom: 4px; line-height:1; }
                .kpi-help { font-size: 12.5px; color: #9ca3af; }

                .section-title { font-size: 22px; font-weight: 900; color: #0f172a;
                                 margin-top: 26px; margin-bottom: 12px; }

                .info-box {
                    background: #faf5ff; border-left: 5px solid #7c3aed;
                    padding: 14px 18px; border-radius: 12px; margin-bottom: 16px;
                    color: #4b5563; line-height: 1.55; font-size: 14px;
                }

                .post-card {
                    background: white; padding: 18px 20px; border-radius: 16px;
                    border: 1px solid #e5e7eb; box-shadow: 0 6px 18px rgba(15,23,42,0.06);
                    margin-bottom: 14px; border-left: 6px solid #6b7280;
                }
                .post-title { font-size: 17px; font-weight: 800; color: #0f172a; margin-bottom: 6px; }
                .post-meta { color: #6b7280; font-size: 13px; margin-bottom: 8px; }
                .post-time { display:inline-block; background:#f1f5f9; color:#475569;
                             padding:2px 9px; border-radius:999px; font-size:12px; font-weight:700; margin-left:6px; }
                .post-text { color: #374151; font-size: 14px; line-height: 1.6; }

                .risk-tag { display:inline-block; padding:3px 11px; border-radius:999px;
                            color:white; font-weight:800; font-size:11.5px; margin-left:8px;
                            text-transform:uppercase; letter-spacing:.3px; }

                .disclaimer {
                    background:#fffbeb; border:1px solid #fcd34d; border-radius:12px;
                    padding:13px 16px; font-size:13px; color:#92400e; margin-bottom:18px; line-height:1.5;
                }

                /* טאבים מקצועיים */
                .stTabs [data-baseweb="tab-list"] {
                    gap: 6px;
                    background: #f1f5f9;
                    padding: 6px;
                    border-radius: 14px;
                    border: 1px solid #e2e8f0;
                }
                .stTabs [data-baseweb="tab"] {
                    height: 44px;
                    border-radius: 10px;
                    padding: 0 18px;
                    font-weight: 700;
                    font-size: 14px;
                    color: #475569;
                    background: transparent;
                    border: none;
                }
                .stTabs [data-baseweb="tab"]:hover {
                    background: #e2e8f0;
                    color: #0f172a;
                }
                .stTabs [aria-selected="true"] {
                    background: white !important;
                    color: #6d28d9 !important;
                    box-shadow: 0 2px 8px rgba(15,23,42,0.08);
                }
                .stTabs [data-baseweb="tab-highlight"] { background: transparent; }

                /* placeholder בהיר ומקצועי בתיבות קלט */
                input::placeholder, textarea::placeholder {
                    color: #94a3b8 !important;
                    opacity: 1 !important;
                    font-style: italic;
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
                    A monitoring tool that helps identify distress signals in Reddit posts and decide which to follow up on.
                    It prioritizes <b>urgent, unanswered posts</b> and surfaces <b>user-level</b> and
                    <b>time-based</b> patterns to help a human reviewer decide where to look first.
                </div>
                <div class="hero-badges">
                    <span class="hero-badge">⏱️ Time-aware prioritization</span>
                    <span class="hero-badge">👤 Author patterns</span>
                    <span class="hero-badge">🚨 Urgency queue</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # הבהרה אחראית — חשוב במשימה רגישה
        st.markdown(
            """
            <div class="disclaimer">
                ⚠️ <b>Decision-support only.</b> Model predictions are imperfect and can miss real
                cases of distress. This dashboard is meant to help a human reviewer prioritize —
                it must not be used as an automated decision about any individual, and any flagged
                post should be reviewed by a person with a clear path to appropriate help resources.
            </div>
            """,
            unsafe_allow_html=True
        )

    # ================= סרגל צד =================
    @staticmethod
    def show_sidebar():
        st.sidebar.header("⚙️ Collection Settings")
        st.sidebar.markdown(
            "Choose subreddits and number of recent posts to collect. "
            "Prefer communities where posts include real body text, not only short titles."
        )

        subreddits_text = st.sidebar.text_input(
            "Subreddits to collect from",
            value="AskReddit, school, work, mentalhealth",
            placeholder="e.g. mentalhealth, depression, offmychest",
            help="Comma-separated list. Choose communities where posts include real body "
                 "text, not only short titles, for more reliable predictions."
        )
        total_limit = st.sidebar.slider(
            "Number of posts to collect",
            min_value=5, max_value=100, value=20, step=5,
            help="How many recent posts to pull from each run."
        )

        subreddits = [s.strip() for s in subreddits_text.split(",") if s.strip()]

        st.sidebar.markdown("---")
        st.sidebar.caption(
            "This tool supports human review. It does not replace professional judgment "
            "or crisis response."
        )
        return subreddits, total_limit

    # ================= KPIs =================
    @staticmethod
    def _kpi_card(label, value, help_text, accent="#7c3aed"):
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:{accent};">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-help">{help_text}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    def show_kpis(self, kpis: dict):
        st.markdown('<div class="section-title">📌 Operational Overview</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1: self._kpi_card("Total Posts", kpis.get("total_posts", 0), "Collected Reddit posts", "#6366f1")
        with c2: self._kpi_card("Distress Rate", f'{kpis.get("distress_rate", 0)}%', "Share classified as distress", "#d97706")
        with c3: self._kpi_card("Urgent Posts", kpis.get("urgent_count", 0), "Urgency score above 70", "#ea580c")
        with c4: self._kpi_card("Unique Authors", kpis.get("unique_authors", 0), "Different Reddit authors", "#6366f1")

        st.markdown("<br>", unsafe_allow_html=True)

        c5, c6, c7, c8 = st.columns(4)
        with c5: self._kpi_card("High Risk", kpis.get("high_risk_count", 0), "High / very high probability", "#dc2626")
        with c6: self._kpi_card("Depression", kpis.get("depression_count", 0), "Depression-related posts", "#d97706")
        with c7: self._kpi_card("Suicidal Risk", kpis.get("suicidal_count", 0), "Suicidal-risk-related posts", "#dc2626")
        with c8: self._kpi_card("No Response", kpis.get("posts_with_no_comments", 0), "Distress posts with no comments", "#0f766e")

    # ================= איכות טקסט =================
    @staticmethod
    def show_text_quality(text_quality: dict):
        st.markdown('<div class="section-title">📝 Data Quality Check</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-box">
                Checks whether the model received real post body text or only short titles.
                Title-only classification tends to create many false positives, so high body coverage
                makes every downstream number more trustworthy.
            </div>
            """,
            unsafe_allow_html=True
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Posts With Body Text", text_quality.get("posts_with_body", 0))
        c2.metric("Body Coverage", f'{text_quality.get("body_coverage_rate", 0)}%')
        c3.metric("Avg. Title Length", text_quality.get("avg_title_length", 0))
        c4.metric("Avg. Body Length", text_quality.get("avg_body_length", 0))

    # ================= ענן מילים =================
    @staticmethod
    def show_wordcloud(wordcloud_text: str):
        st.markdown('<div class="section-title">☁️ Distress Word Cloud</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-box">
                Highlights frequent terms in posts classified as distress, helping spot repeating
                emotional patterns and common topics in risky posts.
            </div>
            """,
            unsafe_allow_html=True
        )
        if not wordcloud_text or len(wordcloud_text.strip()) < 5:
            st.info("Not enough distress-related text to generate a word cloud yet.")
            return

        wc = WordCloud(width=1200, height=500, background_color="white",
                       max_words=120, collocations=False,
                       colormap="magma").generate(wordcloud_text)
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    # ================= גרפים =================
    @staticmethod
    def _style_fig(fig, height=420):
        fig.update_layout(
            height=height,
            margin=dict(l=20, r=20, t=60, b=20),
            font=dict(family="Inter, sans-serif", size=13, color="#374151"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title_font=dict(size=16, color="#0f172a", family="Inter"),
        )
        return fig

    # ----- רכיבי גרפים בודדים (לשימוש בטאבים) -----
    def _render_overview_charts(self, data: dict):
        c1, c2 = st.columns(2)
        with c1:
            type_df = data["type_distribution"]
            if not type_df.empty:
                fig = px.pie(type_df, names="predicted_type", values="count", hole=0.58,
                             title="Prediction Type Distribution",
                             color_discrete_sequence=px.colors.sequential.Agsunset)
                fig.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(self._style_fig(fig), use_container_width=True)
            else:
                st.info("No prediction type data available.")
        with c2:
            risk_df = data["risk_level_distribution"]
            if not risk_df.empty:
                colors = [risk_color(l) for l in risk_df["risk_level"]]
                fig = go.Figure(go.Bar(x=risk_df["risk_level"], y=risk_df["count"],
                                       text=risk_df["count"], textposition="outside",
                                       marker_color=colors))
                fig.update_layout(title="Risk Level Distribution",
                                  xaxis_title="Risk Level", yaxis_title="Number of Posts")
                st.plotly_chart(self._style_fig(fig), use_container_width=True)
            else:
                st.info("No risk level data available.")

    def _render_time_charts(self, data: dict):
        purple_seq = px.colors.sequential.Purples
        c5, c6 = st.columns(2)
        with c5:
            fresh = data["post_freshness_distribution"]
            if not fresh.empty:
                fig = px.bar(fresh, x="freshness_bucket", y="count", text="count",
                             title="Post Freshness Distribution", color="count",
                             color_continuous_scale=purple_seq)
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_title="Post Age", yaxis_title="Number of Posts",
                                  coloraxis_showscale=False)
                st.plotly_chart(self._style_fig(fig), use_container_width=True)
            else:
                st.info("No post creation time was collected yet. "
                        "If Reddit blocks the timestamp, this chart stays empty.")
        with c6:
            rbh = data["risk_by_post_hour"]
            if not rbh.empty:
                fig = px.line(rbh, x="post_hour", y="avg_probability", markers=True,
                              hover_data=["posts_count", "urgent_posts"],
                              title="Average Risk by Post Publishing Hour")
                fig.update_traces(line_color="#7c3aed", marker=dict(size=8, color="#4c1d95"))
                fig.update_layout(xaxis_title="Publishing Hour", yaxis_title="Avg Distress Probability")
                st.plotly_chart(self._style_fig(fig), use_container_width=True)
            else:
                st.info("No publishing hour data available.")

    def _render_user_charts(self, data: dict):
        purple_seq = px.colors.sequential.Purples
        c3, c4 = st.columns(2)
        with c3:
            seg = data["author_segments"]
            if not seg.empty:
                fig = px.bar(seg, x="segment", y="count", text="count",
                             title="Author Risk Segments", color="count",
                             color_continuous_scale=purple_seq)
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_title="Author Segment", yaxis_title="Number of Authors",
                                  coloraxis_showscale=False)
                st.plotly_chart(self._style_fig(fig, 430), use_container_width=True)
            else:
                st.info("No author segment data available.")
        with c4:
            summ = data["author_risk_summary"]
            if not summ.empty:
                top = summ.head(10)
                fig = px.bar(top, x="author", y="avg_urgency", text="avg_urgency",
                             hover_data=["posts_count", "distress_posts", "distress_rate", "max_probability"],
                             title="Top Authors by Average Urgency", color="avg_urgency",
                             color_continuous_scale="OrRd")
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_title="Author", yaxis_title="Average Urgency Score",
                                  coloraxis_showscale=False)
                st.plotly_chart(self._style_fig(fig, 430), use_container_width=True)
            else:
                st.info("No author risk data available.")

    def _render_response_gap(self, data: dict):
        gap = data["engagement_response_gap"]
        if not gap.empty:
            fig = px.scatter(gap, x="num_comments", y="distress_probability",
                             size="urgency_score", color="response_gap",
                             hover_data=["subreddit", "author", "title_preview",
                                         "predicted_type", "risk_level", "score"],
                             title="High-Risk Posts vs Community Response",
                             color_continuous_scale="OrRd")
            fig.update_layout(xaxis_title="Number of Comments", yaxis_title="Distress Probability")
            st.plotly_chart(self._style_fig(fig, 500), use_container_width=True)
        else:
            st.info("No response gap data available.")

    def _render_common_words(self, data: dict):
        purple_seq = px.colors.sequential.Purples
        cw = data["common_words"]
        if not cw.empty:
            fig = px.bar(cw, x="word", y="count", text="count",
                         title="Most Common Words in Posts Classified as Distress",
                         color="count", color_continuous_scale=purple_seq)
            fig.update_traces(textposition="outside")
            fig.update_layout(xaxis_title="Word", yaxis_title="Count", coloraxis_showscale=False)
            st.plotly_chart(self._style_fig(fig, 430), use_container_width=True)
        else:
            st.info("No common words data available.")

    # ----- שמירה על תאימות לאחור: show_charts הישן -----
    def show_charts(self, data: dict):
        st.markdown('<div class="section-title">🎯 Risk & Model Confidence</div>', unsafe_allow_html=True)
        self._render_overview_charts(data)
        st.markdown('<div class="section-title">👤 User-Level Signals</div>', unsafe_allow_html=True)
        self._render_user_charts(data)
        st.markdown('<div class="section-title">⏱️ Time Analysis</div>', unsafe_allow_html=True)
        self._render_time_charts(data)
        st.markdown('<div class="section-title">💬 Response Gap Analysis</div>', unsafe_allow_html=True)
        self._render_response_gap(data)
        st.markdown('<div class="section-title">🔎 Common Words in Distress Posts</div>', unsafe_allow_html=True)
        self._render_common_words(data)

    # ----- פריסת טאבים מקצועית -----
    def show_dashboard(self, data: dict, task_store=None):
        """
        פריסה מאורגנת בטאבים במקום גלילה אינסופית.
        ה-KPIs נשארים מחוץ לטאבים (תמיד גלויים), והשאר מחולק לפי שאלות.
        """
        self.show_kpis(data["kpis"])
        st.markdown("<br>", unsafe_allow_html=True)

        tab_action, tab_overview, tab_time, tab_users, tab_topics, tab_quality, tab_raw = st.tabs([
            "🚨 Action Center",
            "🎯 Overview",
            "⏱️ Timing",
            "👤 Users",
            "💬 Topics & Response",
            "📝 Data Quality",
            "🗂️ Raw Data",
        ])

        with tab_action:
            self.show_urgency_queue(data["urgency_queue"], task_store=task_store)
            st.markdown("---")
            self.show_task_list(task_store)

        with tab_overview:
            st.markdown('<div class="section-title">🎯 Risk & Model Confidence</div>', unsafe_allow_html=True)
            self._render_overview_charts(data)

        with tab_time:
            st.markdown('<div class="section-title">⏱️ When Posts Appear</div>', unsafe_allow_html=True)
            self._render_time_charts(data)

        with tab_users:
            st.markdown('<div class="section-title">👤 User-Level Signals</div>', unsafe_allow_html=True)
            self._render_user_charts(data)

        with tab_topics:
            st.markdown('<div class="section-title">💬 Response Gap Analysis</div>', unsafe_allow_html=True)
            self._render_response_gap(data)
            st.markdown('<div class="section-title">🔎 Common Words</div>', unsafe_allow_html=True)
            self._render_common_words(data)
            self.show_wordcloud(data["wordcloud_text"])

        with tab_quality:
            self.show_text_quality(data["text_quality"])

        with tab_raw:
            self.show_raw_data(data["df"])

    # ================= תור דחיפות =================
    @staticmethod
    def show_urgency_queue(urgency_queue_df, task_store=None):
        st.markdown('<div class="section-title">🚨 Urgency Queue</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-box">
                More useful than sorting by probability alone — it combines model probability,
                predicted type, comments, score, response gap and <b>post recency</b> into one
                urgency score, so a reviewer sees fresh, unanswered, high-risk posts first.
            </div>
            """,
            unsafe_allow_html=True
        )
        if urgency_queue_df.empty:
            st.info("No urgent posts available.")
            return

        for _, row in urgency_queue_df.head(6).iterrows():
            title = esc(row.get("title", ""))
            subreddit = esc(row.get("subreddit", ""))
            author = esc(row.get("author", "unknown"))
            predicted_type = esc(row.get("predicted_type", ""))
            risk_level_raw = row.get("risk_level", "")
            risk_level = esc(risk_level_raw)
            probability = row.get("distress_probability", 0)
            urgency_score = esc(row.get("urgency_score", 0))
            reason = esc(row.get("reason", ""))
            text_preview = esc(row.get("full_text_preview", ""))
            comments = esc(row.get("num_comments", 0))
            score = esc(row.get("score", 0))
            permalink = row.get("permalink", "")
            created_raw = row.get("post_created_at", None)
            if created_raw is None:
                created_raw = row.get("created_utc", None)
            # מטפל ב-NaT / ערכים ריקים של pandas
            try:
                if created_raw is not None and pd.isna(created_raw):
                    created_raw = None
            except (TypeError, ValueError):
                pass
            created_utc = created_raw

            try:
                prob_str = round(float(probability), 3)
            except (TypeError, ValueError):
                prob_str = probability

            abs_time, rel_time = format_post_time(created_utc)
            time_html = ""
            if rel_time:
                tip = esc(abs_time or "")
                time_html = f'<span class="post-time" title="{tip}">🕒 {esc(rel_time)}</span>'

            color = risk_color(risk_level_raw)

            card_html = (
                f'<div class="post-card" style="border-left-color:{color};">'
                f'<div class="post-title">{title}'
                f'<span class="risk-tag" style="background:{color};">{risk_level}</span>'
                f'{time_html}</div>'
                f'<div class="post-meta">'
                f'Subreddit: <b>{subreddit}</b> &nbsp;|&nbsp; '
                f'Author: <b>{author}</b> &nbsp;|&nbsp; '
                f'Type: <b>{predicted_type}</b> &nbsp;|&nbsp; '
                f'Probability: <b>{prob_str}</b> &nbsp;|&nbsp; '
                f'Urgency: <b>{urgency_score}</b> &nbsp;|&nbsp; '
                f'Comments: <b>{comments}</b> &nbsp;|&nbsp; '
                f'Score: <b>{score}</b></div>'
                f'<div class="post-text">{text_preview}</div>'
                f'<div class="post-meta" style="margin-top:10px;">'
                f'Decision reason: <b>{reason}</b></div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

            # שורת פעולות: פתיחה ברדיט + העברה לטיפול
            pl = (permalink or "").strip()
            post_id = pl if pl else f'{row.get("author","")}|{row.get("title","")}'
            bcol1, bcol2 = st.columns([1, 1])
            with bcol1:
                if permalink:
                    st.link_button("Open Reddit Post", permalink, use_container_width=True)
            with bcol2:
                if task_store is not None:
                    already = task_store.has(post_id)
                    if already:
                        st.button("✓ Already in follow-up", key=f"intriage_{post_id}",
                                  disabled=True, use_container_width=True)
                    else:
                        if st.button("➕ Add to follow-up", key=f"add_{post_id}",
                                     use_container_width=True):
                            task_store.add(row.to_dict())
                            st.rerun()

        with st.expander("Show full urgency queue table"):
            st.dataframe(urgency_queue_df, use_container_width=True, hide_index=True)

    # ================= רשימת משימות לטיפול =================
    @staticmethod
    def show_task_list(task_store):
        """
        מציג את רשימת הפוסטים שהבודק העביר לטיפול, עם אפשרות
        לשנות סטטוס, להוסיף הערה, או להסיר. נשמר לקובץ דרך task_store.
        """
        st.markdown('<div class="section-title">✅ Follow-up List</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-box">
                Posts a reviewer manually flagged for follow-up. The list is saved between sessions.
                Marking, status and notes are human decisions — the model only suggests what to look at.
            </div>
            """,
            unsafe_allow_html=True
        )

        if task_store is None:
            st.info("Task store is not connected.")
            return

        tasks = task_store.all()
        counts = task_store.counts()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("In List", counts.get("total", 0))
        c2.metric("Pending", counts.get("pending", 0))
        c3.metric("In Progress", counts.get("in_progress", 0))
        c4.metric("Handled", counts.get("handled", 0))

        if not tasks:
            st.info("No posts added to the follow-up list yet. Use “Add to follow-up” in the urgency queue.")
            return

        status_labels = {"pending": "🕓 Pending",
                         "in_progress": "🔧 In progress",
                         "handled": "✅ Handled"}
        status_order = {"pending": 0, "in_progress": 1, "handled": 2}
        tasks_sorted = sorted(tasks, key=lambda t: (status_order.get(t.get("status"), 0),
                                                    -t.get("urgency_score", 0)))

        for t in tasks_sorted:
            pid = t["post_id"]
            color = risk_color(t.get("risk_level", ""))
            title = esc(t.get("title", ""))
            author = esc(t.get("author", "unknown"))
            subreddit = esc(t.get("subreddit", ""))
            ptype = esc(t.get("predicted_type", ""))
            risk = esc(t.get("risk_level", ""))
            urg = esc(t.get("urgency_score", 0))
            added = esc(t.get("added_at", ""))
            cur_status = t.get("status", "pending")

            header = (
                f'<div class="post-card" style="border-left-color:{color};">'
                f'<div class="post-title">{title}'
                f'<span class="risk-tag" style="background:{color};">{risk}</span></div>'
                f'<div class="post-meta">'
                f'Author: <b>{author}</b> &nbsp;|&nbsp; '
                f'Subreddit: <b>{subreddit}</b> &nbsp;|&nbsp; '
                f'Type: <b>{ptype}</b> &nbsp;|&nbsp; '
                f'Urgency: <b>{urg}</b> &nbsp;|&nbsp; '
                f'Status: <b>{status_labels.get(cur_status, cur_status)}</b> &nbsp;|&nbsp; '
                f'Added: <b>{added}</b></div></div>'
            )
            st.markdown(header, unsafe_allow_html=True)

            ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
            with ctrl1:
                new_status = st.selectbox(
                    "Status", options=list(status_labels.keys()),
                    format_func=lambda s: status_labels[s],
                    index=list(status_labels.keys()).index(cur_status),
                    key=f"status_{pid}"
                )
                if new_status != cur_status:
                    task_store.set_status(pid, new_status)
                    st.rerun()
            with ctrl2:
                note = st.text_input("Reviewer note", value=t.get("note", ""),
                                     key=f"note_{pid}", placeholder="Optional note…")
                if note != t.get("note", ""):
                    task_store.set_note(pid, note)
            with ctrl3:
                if t.get("permalink"):
                    st.link_button("Open", t["permalink"], use_container_width=True)
                if st.button("🗑 Remove", key=f"rm_{pid}", use_container_width=True):
                    task_store.remove(pid)
                    st.rerun()

    # ================= נתונים גולמיים =================
    @staticmethod
    def show_raw_data(df):
        st.markdown('<div class="section-title">🗂️ Raw Prediction Data</div>', unsafe_allow_html=True)
        with st.expander("Show Raw Prediction Data"):
            st.dataframe(df, use_container_width=True, hide_index=True)
