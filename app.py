import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

st.title("🤖 AI Chatbot")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []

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
    with st.chat_message("assistant"):
        try:
            r = client.models.generate_content(model=MODEL, contents=contents)
            reply = r.text
            st.markdown(reply)
        except Exception as e:
            reply = f"Error: {e}"
            st.error(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
