import pandas as pd
import streamlit as st

try:
    from app.model import clean_ticket_text, load_models, predict_ticket
except ImportError:
    from model import clean_ticket_text, load_models, predict_ticket

st.set_page_config(
    page_title="Support Ticket Classifier | DEPI",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern cards, badges, and clean spacing
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.16), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.4rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.85;
        margin: 0;
    }
    .result-card {
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(30, 41, 59, 0.45);
        height: 100%;
    }
    .card-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.75;
        margin-bottom: 0.4rem;
    }
    .card-value {
        font-size: 1.55rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .keyword-badge {
        display: inline-block;
        background: rgba(59, 130, 246, 0.18);
        border: 1px solid rgba(59, 130, 246, 0.45);
        color: #93c5fd;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-family: monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models():
    return load_models()


queue_model, priority_model = get_models()

if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar ---
with st.sidebar:
    st.header("📊 Model Overview")
    st.caption("DEPI Graduation Project · NLP Ticket Routing")

    m1, m2 = st.columns(2)
    m1.metric("Queue Macro-F1", "73.5%")
    m2.metric("Priority Macro-F1", "72.1%")

    st.markdown(
        """
        - **Algorithm:** Tuned `LinearSVC` (`C=2`)
        - **Features:** TF-IDF `(1, 2)`-grams
        - **Targets:** 10 Queues & 3 Priorities
        """
    )

    st.divider()
    st.subheader("🕒 Recent Predictions")
    if st.session_state.history:
        for item in reversed(st.session_state.history[-5:]):
            st.markdown(f"**{item['subject'][:35]}...**")
            st.caption(f"Queue: `{item['queue']}` | Priority: `{item['priority'].upper()}`")
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No tickets classified in this session yet.")

# --- Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🎫 Intelligent Customer Support Ticket Classifier</div>
        <p class="hero-sub">
            Automated NLP routing engine that assigns incoming support tickets to the right department (<b>Queue</b>)
            and determines urgency level (<b>Priority</b>) with explainable keyword insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Tabs ---
tab_single, tab_batch = st.tabs(["✉️ Single Ticket Classifier", "📂 Batch CSV Classifier"])

with tab_single:
    samples = {
        "Custom Input (اكتب تيكت بنفسك)": ("", ""),
        "💳 Billing & Double Charge": (
            "Double charge on my credit card",
            "Hello, I was charged twice for my monthly subscription today. Please refund the extra payment and check my invoice.",
        ),
        "🚨 Critical Server Outage": (
            "Urgent: Production server is completely down",
            "Critical incident! Our entire cloud infrastructure crashed and users are facing severe service disruption. Immediate technical assistance needed.",
        ),
        "📦 Damaged Product Return": (
            "Return damaged device for refund",
            "Hi team, the product I received yesterday arrived broken. I would like to return it and request a replacement or full refund.",
        ),
        "🔌 Smart Home Integration Query": (
            "Smart home integration compatibility",
            "Could you let me know if your software supports integration with Google Assistant, Amazon Alexa, and Apple HomeKit?",
        ),
    }

    col_in, col_out = st.columns([1.05, 1], gap="large")

    with col_in:
        st.subheader("1. Ticket Input")
        selected_sample = st.selectbox("Quick Test Samples:", list(samples.keys()))
        default_subject, default_body = samples[selected_sample]

        subject = st.text_input("Ticket Subject:", value=default_subject, placeholder="e.g., Invoice billing discrepancy")
        body = st.text_area(
            "Ticket Body:",
            value=default_body,
            height=190,
            placeholder="Describe the customer issue in English...",
        )

        classify_btn = st.button("🚀 Classify Ticket", type="primary", use_container_width=True)

    with col_out:
        st.subheader("2. AI Routing Decision")

        if classify_btn:
            if not subject.strip() and not body.strip():
                st.warning("Please enter a subject or body first.")
            else:
                res = predict_ticket(subject, body, queue_model, priority_model)
                st.session_state.history.append(
                    {
                        "subject": subject.strip() or body.strip(),
                        "queue": res["queue"],
                        "priority": res["priority"],
                    }
                )

                # Top summary cards
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(
                        f"""
                        <div class="result-card" style="border-left: 5px solid #3b82f6;">
                            <div class="card-label">Assigned Department</div>
                            <div class="card-value" style="color: #60a5fa;">{res['queue']}</div>
                            <div style="font-size: 0.85rem; opacity: 0.8;">Confidence: <b>{res['queue_confidence']:.1%}</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                priority = res["priority"]
                p_colors = {
                    "high": ("#ef4444", "#f87171", "🔴 HIGH"),
                    "medium": ("#f59e0b", "#fbbf24", "🟡 MEDIUM"),
                    "low": ("#10b981", "#34d399", "🟢 LOW"),
                }
                border_col, text_col, badge_txt = p_colors.get(priority, ("#64748b", "#cbd5e1", priority.upper()))

                with c2:
                    st.markdown(
                        f"""
                        <div class="result-card" style="border-left: 5px solid {border_col};">
                            <div class="card-label">Urgency Priority</div>
                            <div class="card-value" style="color: {text_col};">{badge_txt}</div>
                            <div style="font-size: 0.85rem; opacity: 0.8;">Confidence: <b>{res['priority_confidence']:.1%}</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")

                # Top 3 Queue Confidence Breakdown
                st.markdown("**Top 3 Candidate Departments:**")
                for item in res["top_queues"]:
                    st.progress(
                        min(max(item["confidence"], 0.0), 1.0),
                        text=f"{item['label']} — {item['confidence']:.1%}",
                    )

                # Explainability: Trigger keywords
                st.write("")
                st.markdown("**Key Trigger Words (Why the model decided this):**")
                all_terms = list(dict.fromkeys(res["queue_terms"] + res["priority_terms"]))[:7]
                if all_terms:
                    badges_html = "".join([f'<span class="keyword-badge">{term}</span>' for term in all_terms])
                    st.markdown(badges_html, unsafe_allow_html=True)
                else:
                    st.caption("No strong keyword triggers detected.")

                with st.expander("View Cleaned Text Sent to Model"):
                    st.code(res["cleaned_text"], language="text")
        else:
            st.info(" Select a sample ticket or type a message on the left, then click **Classify Ticket**.")

with tab_batch:
    st.subheader("Batch Classify Support Tickets from CSV")
    st.write("Upload a CSV file containing a `text` column (or `subject` and `body` columns) to classify all rows at once.")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:", batch_df.head(3))

        if st.button("⚡ Run Batch Classification", type="primary"):
            if "text" in batch_df.columns:
                raw_series = batch_df["text"].fillna("").astype(str)
            elif "subject" in batch_df.columns and "body" in batch_df.columns:
                raw_series = (batch_df["subject"].fillna("") + " " + batch_df["body"].fillna("")).str.strip()
            elif "body" in batch_df.columns:
                raw_series = batch_df["body"].fillna("").astype(str)
            else:
                st.error("CSV must contain either a 'text' column or 'subject'/'body' columns.")
                st.stop()

            cleaned_series = raw_series.apply(clean_ticket_text)
            batch_df["predicted_queue"] = queue_model.predict(cleaned_series)
            batch_df["predicted_priority"] = priority_model.predict(cleaned_series)

            st.success(f"Classified {len(batch_df)} tickets successfully!")

            b1, b2 = st.columns(2)
            with b1:
                st.markdown("**Tickets by Predicted Queue**")
                st.bar_chart(batch_df["predicted_queue"].value_counts())
            with b2:
                st.markdown("**Tickets by Predicted Priority**")
                st.bar_chart(batch_df["predicted_priority"].value_counts())

            st.dataframe(batch_df.head(20), use_container_width=True)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Classified CSV",
                data=csv_out,
                file_name="classified_tickets.csv",
                mime="text/csv",
            )