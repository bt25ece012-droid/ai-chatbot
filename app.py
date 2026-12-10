import ast
import operator
import random
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
HEADERS = {"User-Agent": "zap-chatbot-streamlit/1.0"}

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Fog", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 71: "Light snow",
    73: "Snow", 75: "Heavy snow", 80: "Rain showers", 81: "Rain showers",
    82: "Violent rain showers", 95: "Thunderstorm", 96: "Thunderstorm with hail",
    99: "Thunderstorm with hail",
}

STYLES = {
    "Auto": "",
    "Realistic photo": "ultra realistic photograph, natural lighting, high detail",
    "Digital art": "digital art, vibrant colors, detailed illustration",
    "Anime": "anime style, clean lines, vivid colors",
    "3D render": "3D render, soft lighting, high quality",
    "Painting": "oil painting, rich textures, artistic",
}


# ---------- CHAT TOOLS ----------
def get_weather(city: str) -> dict:
    """Get live current weather and a 3-day forecast for a city.

    Args:
        city: City name, for example "Ghaziabad" or "London".
    """
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            headers=HEADERS, timeout=10,
        ).json()
        if not geo.get("results"):
            return {"error": f"City '{city}' not found."}
        p = geo["results"][0]
        w = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "timezone": "auto",
                "forecast_days": 3,
            },
            headers=HEADERS, timeout=10,
        ).json()
        cur, d = w["current"], w["daily"]
        return {
            "location": f"{p['name']}, {p.get('country', '')}",
            "temperature_c": cur["temperature_2m"],
            "feels_like_c": cur["apparent_temperature"],
            "humidity_percent": cur["relative_humidity_2m"],
            "wind_kmh": cur["wind_speed_10m"],
            "condition": WEATHER_CODES.get(cur["weather_code"], "Unknown"),
            "forecast": [
                {
                    "date": d["time"][i],
                    "condition": WEATHER_CODES.get(d["weather_code"][i], "Unknown"),
                    "max_c": d["temperature_2m_max"][i],
                    "min_c": d["temperature_2m_min"][i],
                    "rain_chance_percent": d["precipitation_probability_max"][i],
                }
                for i in range(len(d["time"]))
            ],
        }
    except Exception as e:
        return {"error": str(e)}


def get_news(query: str) -> dict:
    """Get the latest news headlines for any topic. Also use this for live cricket
    scores, match results and sports updates (for example "India vs Australia score").

    Args:
        query: Topic to search, for example "India cricket score" or "world news today".
    """
    try:
        r = requests.get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            headers=HEADERS, timeout=10,
        )
        root = ET.fromstring(r.content)
        items = []
        for it in root.iter("item"):
            items.append({
                "title": it.findtext("title"),
                "published": it.findtext("pubDate"),
                "source": it.findtext("source"),
            })
            if len(items) >= 8:
                break
        return {"query": query, "headlines": items} if items else {"error": "No news found."}
    except Exception as e:
        return {"error": str(e)}


def get_current_time(timezone: str = "Asia/Kolkata") -> dict:
    """Get the current date and time in a timezone.

    Args:
        timezone: IANA timezone, for example "Asia/Kolkata", "America/New_York", "Europe/London".
    """
    try:
        now = datetime.now(ZoneInfo(timezone))
        return {"timezone": timezone, "datetime": now.strftime("%A, %d %B %Y, %I:%M %p")}
    except Exception as e:
        return {"error": str(e)}


def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert money between currencies using the latest exchange rate.

    Args:
        amount: Amount to convert.
        from_currency: 3-letter code, for example "USD".
        to_currency: 3-letter code, for example "INR".
    """
    try:
        r = requests.get(
            "https://api.frankfurter.dev/v1/latest",
            params={"amount": amount, "from": from_currency.upper(), "to": to_currency.upper()},
            headers=HEADERS, timeout=10,
        ).json()
        if "rates" not in r:
            return {"error": "Could not convert. Check the currency codes."}
        return {"converted": r["rates"][to_currency.upper()], "rate_date": r.get("date")}
    except Exception as e:
        return {"error": str(e)}


def wikipedia_summary(topic: str) -> dict:
    """Get a short Wikipedia summary about a topic, person or place.

    Args:
        topic: Topic to look up, for example "Chandrayaan-3".
    """
    try:
        r = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ', '_')}",
            headers=HEADERS, timeout=10,
        )
        if r.status_code != 200:
            return {"error": f"No Wikipedia page found for '{topic}'."}
        d = r.json()
        return {"title": d.get("title"), "summary": d.get("extract")}
    except Exception as e:
        return {"error": str(e)}


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> dict:
    """Evaluate a math expression exactly.

    Args:
        expression: For example "(25 * 4) + 18 / 3" or "2 ** 10".
    """
    try:
        return {"result": _eval(ast.parse(expression, mode="eval").body)}
    except Exception as e:
        return {"error": str(e)}


TOOLS = [get_weather, get_news, get_current_time, convert_currency, wikipedia_summary, calculate]


# ---------- IMAGE GENERATION ----------
def improve_prompt(client, text, style):
    """Turn the user's idea (Hindi/Hinglish/English) into a detailed English image prompt."""
    try:
        r = client.models.generate_content(
            model=MODEL,
            contents=(
                "Rewrite this image idea as one detailed English prompt for an AI image "
                "generator. Output only the prompt, nothing else.\n"
                f"Idea: {text}\nStyle: {style or 'any suitable style'}"
            ),
        )
        out = (r.text or "").strip()
        return out if out else text
    except Exception:
        return f"{text}, {style}" if style else text


def generate_image(prompt, width=1024, height=1024):
    url = "https://image.pollinations.ai/prompt/" + urllib.parse.quote(prompt)
    r = requests.get(
        url,
        params={
            "width": width,
            "height": height,
            "nologo": "true",
            "seed": random.randint(1, 10_000_000),
        },
        headers=HEADERS,
        timeout=120,
    )
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
        raise RuntimeError(f"Image service ne image nahi di (status {r.status_code}).")
    return r.content


def system_prompt():
    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        "Your name is Zap. You are a smart, friendly AI assistant like Gemini or ChatGPT. "
        "Talk about anything: casual chat, studies, coding, math, advice, science, and more. "
        "Reply in the same language the user uses: Hindi, Hinglish or English. "
        f"Current date and time: {now}. "
        "For live or current information, always call the tools instead of guessing: "
        "get_weather for temperature and weather, get_news for news, live cricket scores "
        "and sports updates, get_current_time for time in any country, convert_currency "
        "for exchange rates, wikipedia_summary for facts, calculate for arithmetic. "
        "For cricket and sports, tell the user the data comes from the latest news headlines "
        "and may not be ball-by-ball. "
        "You can also create images: tell users to turn on 'Image mode' in the sidebar and "
        "describe the image they want. "
        "Solve math problems step by step and write formulas in LaTeX with $...$. "
        "Use clear formatting."
    )


# ---------- APP ----------
st.set_page_config(page_title="Zap", page_icon="⚡")
st.title("⚡ Zap")
st.caption("Zap: tez jawab, live mausam, news, cricket, math, images aur kuch bhi")

# User messages on the left, Zap replies on the right
st.markdown(
    """
    <style>
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]),
    div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
        flex-direction: row-reverse;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

EXAMPLES = [
    "Ghaziabad ka mausam kaisa hai?",
    "India ka latest cricket score kya hai?",
    "Abhi London mein kitne baje hain?",
    "250 USD kitne INR hue?",
    "Solve karo: x^2 - 5x + 6 = 0",
]

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("🎨 Image mode")
    image_mode = st.toggle("Image banao (on karo)")
    style_name = st.selectbox("Style", list(STYLES.keys()), disabled=not image_mode)
    st.divider()
    st.subheader("Try karo")
    for ex in EXAMPLES:
        st.write("- " + ex)
    if st.button("🆕 New Chat"):
        st.session_state.messages = []
        st.rerun()

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("image"):
            st.image(m["image"])
            st.download_button(
                "⬇️ Download image",
                data=m["image"],
                file_name="zap_image.png",
                mime="image/png",
                key=f"dl_{i}",
            )

placeholder = "Image ka description likho..." if image_mode else "Message likho..."
prompt = st.chat_input(placeholder)

if prompt:
    if image_mode:
        st.session_state.messages.append({"role": "user", "content": "🎨 " + prompt})
        with st.chat_message("user"):
            st.markdown("🎨 " + prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Image ban rahi hai... 10-30 second lagenge"):
                    better = improve_prompt(client, prompt, STYLES[style_name])
                    img = generate_image(better)
                st.image(img)
                st.caption("Prompt: " + better)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Ye lo aapki image ⚡\n\n*Prompt: " + better + "*",
                    "image": img,
                })
                st.rerun()
            except Exception as e:
                msg = f"⚠️ Image nahi ban saki: {e}"
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
    else:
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
            reply = None
            last_error = None
            with st.spinner("Soch raha hu..."):
                for tools in (TOOLS, None):
                    try:
                        r = client.models.generate_content(
                            model=MODEL,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt(),
                                tools=tools,
                            ),
                        )
                        reply = r.text or "Koi jawab nahi mila, dobara try karo."
                        break
                    except Exception as e:
                        last_error = e
            if reply is None:
                reply = f"⚠️ Error: {last_error}"
                st.error(reply)
            else:
                st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})
