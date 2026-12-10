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
