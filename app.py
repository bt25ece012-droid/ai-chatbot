from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from google import genai
from google.genai import types

MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

st.set_page_config(page_title="AI Chatbot", page_icon="🤖")
st.title("🤖 AI Chatbot")
st.caption("Baatcheet, news, cricket, mausam, math, coding, kuch bhi poocho")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

SEARCH = types.Tool(google_search=types.GoogleSearch())
CODE = types.Tool(code_execution=types.ToolCodeExecution())
TOOL_SETS = [[SEARCH, CODE], [SEARCH]]

EXAMPLES = [
    "India ka latest cricket score kya hai?",
    "Duniya ki aaj ki top news batao",
    "Delhi ka mausam kaisa hai?",
    "Solve karo: x^2 - 5x + 6 = 0",
    "250 USD kitne INR hue?",
    "Python mein binary search likho",
]


def system_prompt():
    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        "You are a smart, friendly AI assistant like Gemini or ChatGPT. "
        "You can talk about anything: casual chat, studies, coding, advice, news, sports, "
        "science, engineering, and more. "
        "Reply in the same language the user uses: Hindi, Hinglish or English. "
        f"Current date and time: {now}. "
        "For anything current (news from anywhere in the world, live cricket and sports "
        "scores, weather, prices, exchange rates, recent events), use Google Search and "
        "give the latest facts. "
        "For any math, physics or calculation problem, solve it step by step and use code "
        "execution to verify the numeric answer. Write math using LaTeX with $...$ for "
        "inline and $$...$$ for display equations. Give the final answer clearly at the end. "
        "Use clear formatting, headings, lists and code blocks when helpful."
    )


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Try karo")
    for ex in EXAMPLES:
        st.write("- " + ex)
    if st.button("🆕 New Chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])


def stream_reply(contents):
    last_error = None
    for model in MODELS:
        for tools in TOOL_SETS:
            started = False
            try:
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt(),
                        tools=tools,
                    ),
                ):
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except Exception as e:
                last_error = e
                if started:
                    raise
    raise last_error


prompt = st.chat_input("Message likho...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(contents))
        except Exception as e:
            reply = f"⚠️ Error: {e}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
