
import json
from pathlib import Path

import streamlit as st
import joblib
import pandas as pd

# -------------------------------
# PROJECT CONFIGURATION
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

st.set_page_config(
    page_title="SpamShield | AI Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #f8fafc;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #60a5fa;
}
.subtitle {
    color: #94a3b8;
    font-size: 16px;
}
.metric-card {
    background: #1e293b;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #334155;
}
.result-card {
    padding: 22px;
    border-radius: 14px;
    margin-top: 15px;
}
.spam {
    background: #451a25;
    border: 1px solid #ef4444;
}
.ham {
    background: #12352c;
    border: 1px solid #22c55e;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    metrics = load_metrics()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# -------------------------------
# SESSION HISTORY
# -------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">🛡️ SpamShield</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered SMS Spam Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("🛡️ SpamShield")

page = st.sidebar.radio(
    "Navigation",
    [
        "Message Detector",
        "Dashboard",
        "Detection History",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Powered by Python & Machine Learning")


# -------------------------------
# MESSAGE DETECTOR
# -------------------------------

if page == "Message Detector":

    st.header("📩 Message Detection")

    st.write(
        "Enter an SMS message below to check whether "
        "it is Spam or Genuine."
    )

    message = st.text_area(
        "Enter your message",
        placeholder="Example: Congratulations! You won a prize...",
        height=150
    )

    if st.button("🔍 Analyze Message", type="primary"):

        if not message.strip():
            st.warning("Please enter a message first.")

        else:
            prediction = model.predict([message])[0]

            probabilities = model.predict_proba([message])[0]

            classes = list(model.classes_)
            spam_index = classes.index("spam")

            spam_probability = probabilities[spam_index] * 100

            is_spam = prediction == "spam"

            st.session_state.history.append({
                "Message": message,
                "Result": "Spam" if is_spam else "Genuine",
                "Spam Probability": round(spam_probability, 2)
            })

            if is_spam:

                st.markdown(
                    f"""
                    <div class="result-card spam">
                    <h2>🚨 Spam Message Detected</h2>
                    <h3>Spam probability: {spam_probability:.2f}%</h3>
                    <p>This message has been classified as spam.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-card ham">
                    <h2>✅ Genuine Message</h2>
                    <h3>Spam probability: {spam_probability:.2f}%</h3>
                    <p>This message has been classified as genuine.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.progress(float(spam_probability / 100))

            st.caption(
                "Prediction is a machine-learning estimate, "
                "not a guarantee of message safety."
            )



# -------------------------------
# DASHBOARD
# -------------------------------

elif page == "Dashboard":

    st.header("📊 Model Performance Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{metrics['f1_score'] * 100:.2f}%"
    )

    st.markdown("---")

    st.subheader("Model Information")

    st.write("Model:", metrics["model"])
    st.write("Algorithm: Multinomial Naive Bayes")
    st.write("Feature Extraction: TF-IDF")

    st.markdown("---")

    st.subheader("Detection Activity")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        spam_count = (
            history_df["Result"] == "Spam"
        ).sum()

        genuine_count = (
            history_df["Result"] == "Genuine"
        ).sum()

        col1, col2 = st.columns(2)

        col1.metric("Spam Messages", int(spam_count))
        col2.metric("Genuine Messages", int(genuine_count))

        st.dataframe(
            history_df,
            use_container_width=True
        )

    else:

        st.info(
            "No messages analyzed in this session yet."
        )

# -------------------------------
# DETECTION HISTORY
# -------------------------------

elif page == "Detection History":

    st.header("🕘 Detection History")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv_data,
            file_name="spamshield_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No detection history available yet.")


# -------------------------------
# ABOUT PROJECT
# -------------------------------

elif page == "About Project":

    st.header("ℹ️ About SpamShield")

    st.write("""
    SpamShield is a machine-learning based SMS spam detection
    application developed using Python.

    **Main Features:**

    - SMS spam classification
    - TF-IDF text feature extraction
    - Multinomial Naive Bayes classifier
    - Prediction probability
    - Performance dashboard
    - Detection history
    - CSV export

    **Technologies Used:**

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Joblib
    """)

    st.success("Developed as an AI & Machine Learning portfolio project.")

# -------------------------------
# FOOTER
# -------------------------------

st.markdown("---")

st.caption(
    "SpamShield | AI & Machine Learning Project | Python"
)
