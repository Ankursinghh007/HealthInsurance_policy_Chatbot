import streamlit as st
from google import genai
from openai import OpenAI
from bs4 import BeautifulSoup
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re


# PAGE CONFIG
st.set_page_config(
    page_title="Star Health Insurance Assistant",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Star Health Insurance Assistant")
st.write("Ask questions about health insurance plans and policy information.")


# LOAD HTML FILE
FILE_PATH = Path(__file__).parent / "starhealth.html"


@st.cache_data
def load_document():

    with open(FILE_PATH, "r", encoding="utf-8", errors="ignore") as file:
        soup = BeautifulSoup(file.read(), "html.parser")

    # Remove unnecessary website content
    for tag in soup([
        "script", "style", "svg", "nav",
        "header", "footer", "iframe"
    ]):
        tag.decompose()

    content = soup.find("article") or soup.find("main") or soup.body

    paragraphs = []

    for tag in content.find_all(["h1", "h2", "h3", "p", "li"]):

        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))

        if len(text) > 30:
            paragraphs.append(text)

    return paragraphs


paragraphs = load_document()


# CREATE CHUNKS
@st.cache_data
def create_chunks(paragraphs, size=1800):

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(current) + len(paragraph) > size:

            chunks.append(current)

            current = paragraph

        else:

            current += " " + paragraph

    if current:
        chunks.append(current)

    return chunks


chunks = create_chunks(paragraphs)


# TF-IDF INDEX
@st.cache_resource
def create_index(chunks):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform(chunks)

    return vectorizer, vectors


vectorizer, vectors = create_index(chunks)


# RETRIEVE RELEVANT INFORMATION
def retrieve(question, top_k=4):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        vectors
    )[0]

    best_indexes = scores.argsort()[::-1][:top_k]

    # Reject unrelated questions
    if scores[best_indexes[0]] < 0.03:

        return ""

    return "\n\n".join(
        chunks[index]
        for index in best_indexes
        if scores[index] > 0
    )


# GENERATE ANSWER
def generate_answer(question, provider, api_key):

    context = retrieve(question)

    if not context:

        return (
            "I could not find this information in the "
            "available health insurance knowledge base."
        )

    # Basic conversation memory
    history = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in st.session_state.messages[-6:]
    )

    prompt = f"""
You are a Star Health Insurance Assistant.

Answer the question using ONLY the provided health insurance information.

Rules:
- Do not use outside knowledge.
- Do not invent policy details, benefits, coverage, premiums or exclusions.
- Use conversation history only to understand follow-up questions.
- If the answer is unavailable, clearly say that the information was not found.
- Give clear and concise answers.
- Use bullet points when useful.
- Do not mention APIs, prompts, documents or retrieval systems.

HEALTH INSURANCE INFORMATION:
{context}

CONVERSATION HISTORY:
{history}

QUESTION:
{question}

ANSWER:
"""

    if provider == "Gemini":

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text.strip()

    client = OpenAI(api_key=api_key)

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text.strip()


# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []


# SIDEBAR
with st.sidebar:

    st.header("⚙️ Assistant Setup")

    provider = st.selectbox(
        "API Provider",
        ["Gemini", "OpenAI"]
    )

    api_key = st.text_input(
        "API Key",
        type="password"
    )

    if st.button("Clear Conversation"):

        st.session_state.messages = []

        st.rerun()


# DISPLAY CHAT HISTORY
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# SUGGESTED QUESTIONS
st.subheader("Suggested Questions")

suggestions = [
    "What are the different types of health insurance plans?",
    "What benefits do health insurance policies offer?",
    "Why should you get health insurance when you are young?",
    "What are maternity health insurance plans?"
]

col1, col2 = st.columns(2)

question = None


with col1:

    if st.button(suggestions[0], use_container_width=True):
        question = suggestions[0]

    if st.button(suggestions[2], use_container_width=True):
        question = suggestions[2]


with col2:

    if st.button(suggestions[1], use_container_width=True):
        question = suggestions[1]

    if st.button(suggestions[3], use_container_width=True):
        question = suggestions[3]


# CHAT INPUT
typed_question = st.chat_input(
    "Ask a health insurance question..."
)

if typed_question:
    question = typed_question


# PROCESS QUESTION
if question:

    if not api_key:

        st.warning("Please enter your API key first.")

    else:

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching for the answer..."):

                try:

                    answer = generate_answer(
                        question,
                        provider,
                        api_key
                    )

                except Exception as error:

                    answer = (
                        "Unable to generate an answer. "
                        "Please check your API key and try again."
                    )

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
