from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from google import genai
from google.genai import types

# Pehla model try hoga, na chale toh agla. Aap yahan apne pasand ke models daal sakte ho.
MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

st.set_page_config(page_title="AI Chatbot", page_icon="🤖")
st.title("🤖 AI Chatbot")
st.caption("Baatcheet, news, cricket, mausam, math, coding, kuch bhi poocho")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

SEARCH = types.Tool(google_search=types.GoogleSearch())
CODE = types.Tool(code_execution=types.ToolCodeExecution())
TOOL_SETS = [[SEARCH, CODE], [SEARCH]]


def system_prompt():
    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        "You are a smart, friendly AI assistant like Gemini or ChatGPT. "
        "You can talk about anything: casual chat, studies, coding, advice, news, sports, science, "
        "engineering, and more. "
        "Reply in the same language the user uses: Hindi, Hinglish or English. "
        f"Current date and time: {now}. "
        "For anything current (news from anywhere in the world, live cricket and sports scores, "
        "weather, prices, exchange rates, recent events), use Google Search and give the latest facts. "
        "For any math, physics or calculation problem, solve it step by step and use code execution "
        "to verify the numeric answer. Write math using LaTeX with $...$ for inline and $$...$$ for "
        "display equations. Give the final answer clearly at the end. "
        "Use clear formatting, headings, lists and code blocks when helpful."
    )


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Try karo")
    st.markdown(
        "- India ka latest cricket score kya hai?\n"
        "- Duniya ki aaj ki top news batao\n"
        "- Delhi ka mausam kaisa hai?\n"
