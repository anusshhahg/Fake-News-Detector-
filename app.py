"""
app.py
------
Streamlit UI for the Fake News Detector.

Run locally:
    streamlit run app.py

Deploy for free on Streamlit Community Cloud by pointing it at this file.
"""

import os
import joblib
import streamlit as st

from utils import clean_text, get_sentiment, sentiment_label

# --------------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join("model", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join("model", "tfidf_vectorizer.pkl")

# --------------------------------------------------------------------------
# Custom CSS for a cleaner, more polished look
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main { padding-top: 1rem; }
        .app-title {
            font-size: 2.3rem;
            font-weight: 800;
            margin-bottom: 0.1rem;
        }
        .app-subtitle {
            color: #8a8f98;
            font-size: 1.02rem;
            margin-bottom: 1.6rem;
        }
        .result-card {
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-top: 1rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(128,128,128,0.25);
        }
        .result-real {
            background: linear-gradient(135deg, rgba(46,204,113,0.15), rgba(46,204,113,0.05));
            border-color: rgba(46,204,113,0.4);
        }
        .result-fake {
            background: linear-gradient(135deg, rgba(231,76,60,0.15), rgba(231,76,60,0.05));
            border-color: rgba(231,76,60,0.4);
        }
        .result-label {
            font-size: 1.6rem;
            font-weight: 800;
        }
        .confidence-text {
            color: #8a8f98;
            font-size: 0.95rem;
        }
        .stat-chip {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(128,128,128,0.15);
            font-size: 0.85rem;
            margin-right: 0.4rem;
        }
        div.stButton > button {
            width: 100%;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.6rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Cached model loading
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_artifacts()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📰 About this project")
    st.write(
        "An NLP-based fake news classifier built with **Python** and "
        "**Streamlit**, using **NLTK** for text preprocessing and "
        "**VADER** sentiment analysis, with a TF-IDF + Logistic "
        "Regression model under the hood."
    )
    st.markdown("---")
    st.markdown("### ⚙️ How it works")
    st.write(
        "1. Text is cleaned & lemmatized with NLTK\n"
        "2. TF-IDF converts it into numeric features\n"
        "3. A trained Logistic Regression model predicts REAL vs FAKE\n"
        "4. VADER analyzes the emotional tone of the text"
    )
    st.markdown("---")
    st.markdown("### 🧪 Try an example")
    example_choice = st.selectbox(
        "Load a sample headline",
        [
            "— select —",
            "Real-style example",
            "Fake-style example",
        ],
    )

EXAMPLES = {
    "Real-style example": (
        "Officials confirmed on Tuesday that the national election results "
        "will be reviewed following a committee meeting held in the capital. "
        "Follow-up coverage is expected once further verification is complete."
    ),
    "Fake-style example": (
        "SHOCKING: Secret insider reveals the TRUTH about the vaccine that "
        "the media refuses to show you. Thousands have already shared this "
        "before it gets taken offline!"
    ),
}

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<div class="app-title">📰 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Paste a headline or article snippet and get an '
    "instant credibility prediction with sentiment context.</div>",
    unsafe_allow_html=True,
)

if model is None or vectorizer is None:
    st.error(
        "⚠️ No trained model found. Run `python train_model.py` first "
        "(after `python generate_dataset.py` if `data/news.csv` doesn't exist) "
        "to create the `model/` artifacts, then reload this app."
    )
    st.stop()

default_text = EXAMPLES.get(example_choice, "")
user_input = st.text_area(
    "Enter a news headline or article text",
    value=default_text,
    height=180,
    placeholder="e.g. Officials confirmed today that new economic data will be released next week...",
)

analyze_clicked = st.button("🔍 Analyze")

# --------------------------------------------------------------------------
# Prediction + Sentiment
# --------------------------------------------------------------------------
if analyze_clicked:
    if not user_input or not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing..."):
            cleaned = clean_text(user_input)
            if not cleaned:
                st.warning(
                    "Couldn't extract meaningful text from your input — try a longer passage."
                )
                st.stop()

            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            proba = model.predict_proba(vec)[0]
            confidence = proba[pred] * 100

            sentiment = get_sentiment(user_input)
            s_label = sentiment_label(sentiment["compound"])

        is_real = pred == 1
        card_class = "result-real" if is_real else "result-fake"
        label_text = "✅ Likely REAL" if is_real else "🚫 Likely FAKE"

        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div class="result-label">{label_text}</div>
                <div class="confidence-text">Model confidence: <b>{confidence:.1f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 📊 Prediction breakdown")
            st.progress(int(proba[1] * 100), text=f"REAL probability: {proba[1]*100:.1f}%")
            st.progress(int(proba[0] * 100), text=f"FAKE probability: {proba[0]*100:.1f}%")

        with col2:
            st.markdown("#### 💬 Sentiment analysis")
            st.write(
                f'<span class="stat-chip">Overall: {s_label}</span>'
                f'<span class="stat-chip">Compound: {sentiment["compound"]:.2f}</span>',
                unsafe_allow_html=True,
            )
            st.write(
                f"Positive: `{sentiment['pos']:.2f}`  |  "
                f"Neutral: `{sentiment['neu']:.2f}`  |  "
                f"Negative: `{sentiment['neg']:.2f}`"
            )

        with st.expander("🔎 See cleaned/preprocessed text used by the model"):
            st.code(cleaned or "(no tokens remained after cleaning)")

        st.caption(
            "⚠️ This is a demo classifier trained on a small sample dataset for "
            "educational purposes — predictions should not be used as a sole "
            "source of fact-checking."
        )

st.markdown("---")
st.caption("Built with Python, Streamlit & NLTK · Deploy free on Streamlit Community Cloud")
