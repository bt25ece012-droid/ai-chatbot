import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
SYSTEM = (
    "You are a helpful, friendly AI assistant. Answer any question on any topic. "
    "Reply in the same language the user uses: Hindi, Hinglish or English. "
    "Use clear formatting with headings, lists and code blocks when helpful."
)

st.set_page_config(page_title="AI Chatbot", page_icon="🤖")
st.title("🤖 AI Chatbot")
st.caption("Kuch bhi poocho: Hindi, Hinglish ya English mein")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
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
            config=types.GenerateContentConfig(system_instruction=SYSTEM),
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
