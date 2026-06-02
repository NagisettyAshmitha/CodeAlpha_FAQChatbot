import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------- CSS ----------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#000000,#0f172a,#111827);
}

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.title{
    text-align:center;
    color:white;
    font-size:45px;
    font-weight:bold;
}

.subtitle{
    text-align:center;
    color:#94a3b8;
    margin-bottom:25px;
}

.user{
    background:#2563eb;
    color:white;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
}

.bot{
    background:#1e293b;
    color:white;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
    border-left:4px solid #06b6d4;
}

.stTextInput input{
    background:#1e293b;
    color:white;
}

.stButton button{
    width:100%;
    background:linear-gradient(90deg,#06b6d4,#2563eb);
    color:white;
    border:none;
    border-radius:10px;
    height:50px;
    font-size:18px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🤖 AI FAQ Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions about AI, Python, NLP and Machine Learning</div>',
    unsafe_allow_html=True
)

# ---------- Load FAQ ----------
data = pd.read_csv("faq.csv")

questions = data["question"]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# ---------- Chat History ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
st.markdown(
    "<h4 style='color:white;'>💬 Ask Your Question</h4>",
    unsafe_allow_html=True
)

user_question = st.text_input(
    "",
    label_visibility="collapsed"
)    


if st.button("🚀 Ask"):

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match = similarity.argmax()

    answer = data.iloc[best_match]["answer"]

    st.session_state.messages.append(
        ("user", user_question)
    )

    st.session_state.messages.append(
        ("bot", answer)
    )

# ---------- Display Chat ----------
for sender, message in st.session_state.messages:

    if sender == "user":
        st.markdown(
            f'<div class="user">👤 {message}</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f'<div class="bot">🤖 {message}</div>',
            unsafe_allow_html=True
        )

st.markdown("---")

st.markdown(
    """
    <div style='text-align:center;color:white;'>
    🤖 Developed for CodeAlpha AI Internship
    </div>
    """,
    unsafe_allow_html=True
)