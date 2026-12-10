from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

st.set_page_config(page_title="AI Chatbot", page_icon="🤖")
st.title("🤖 AI Chatbot")
st.caption("Cricket score, news, mausam, aur kuch bhi poocho")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def system_prompt():
    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        "You are a helpful, friendly AI assistant like Gemini or ChatGPT. "
        "Answer any question on any topic. "
        "Reply in the same language the user uses: Hindi, Hinglish or English. "
        f"Current date and time: {now}. "
        "For anything current, such as live cricket scores, sports results, news, "
        "weather, prices, exchange rates or recent events, use Google Search and "
        "give the latest information. Use clear formatting when helpful."
    )


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Try karo")
    st.markdown(
        "- India ka latest cricket score kya hai?\n"
        "- Aaj ki top news batao\n"
        "- Delhi ka mausam kaisa hai?\n"
        "- 250 USD kitne INR hue?\n"
        "- Python mein list aur tuple ka fark samjhao"
    )
    if st.button("🆕 New Chat"):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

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

    def stream():
        for chunk in client.models.generate_content_stream(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt(),
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        ):
            if chunk.text:
                yield chunk.text

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream())
        except Exception as e:
            reply = f"⚠️ Error: {e}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
