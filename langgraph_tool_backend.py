# langgraph_tool_backend.py

import os
import sqlite3
from datetime import datetime
from typing import Annotated, TypedDict
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchResults, DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Kolkata")

# -------------------
# 1. LLM
# -------------------
llm = ChatOpenAI(model="gpt-4o-mini")

# -------------------
# 2. Tools (real-time capable)
# -------------------

# --- Web search: Tavily if a key is present (better quality), else DuckDuckGo ---
if os.getenv("TAVILY_API_KEY"):
    from langchain_tavily import TavilySearch

    search_tool = TavilySearch(max_results=5, topic="general")
    search_tool.name = "web_search"
else:
    search_tool = DuckDuckGoSearchRun(region="us-en")
    search_tool.name = "web_search"
search_tool.description = (
    "Search the live web for current information: facts that may have changed, "
    "prices, products, people, events, documentation. Input is a search query."
)

# --- News search: recent headlines ---
news_tool = DuckDuckGoSearchResults(backend="news", region="us-en", max_results=6)
news_tool.name = "news_search"
news_tool.description = (
    "Search the latest news articles. Use for breaking news, recent events, "
    "and anything the user describes as 'latest', 'today' or 'recent'."
)


@tool
def get_current_datetime() -> dict:
    """Get the current date, time and weekday. Use for any question about 'today', 'now', or date math."""
    now = datetime.now(ZoneInfo(TIMEZONE))
    return {
        "iso": now.isoformat(),
        "date": now.strftime("%A, %d %B %Y"),
        "time": now.strftime("%I:%M %p"),
        "timezone": TIMEZONE,
    }


@tool
def get_weather(city: str) -> dict:
    """Get current weather and today's forecast for a city (e.g. 'Delhi', 'London')."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).json()
        if not geo.get("results"):
            return {"error": f"Could not find city '{city}'"}
        place = geo["results"][0]
        data = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 3,
            },
            timeout=10,
        ).json()
        return {
            "location": f"{place['name']}, {place.get('country', '')}",
            "current": data.get("current"),
            "daily_forecast": data.get("daily"),
            "units": {"current": data.get("current_units"), "daily": data.get("daily_units")},
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def fetch_webpage(url: str) -> str:
    """Fetch and read the text content of a web page URL (e.g. a link found via web_search)."""
    try:
        from bs4 import BeautifulSoup

        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:6000]
    except Exception as e:
        return f"Error fetching page: {e}"


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a symbol (e.g. 'AAPL', 'TSLA') via Alpha Vantage."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHAVANTAGE_API_KEY is not set"}
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
            timeout=10,
        )
        return r.json()
    except Exception as e:
        return {"error": str(e)}


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


tools = [search_tool, news_tool, get_current_datetime, get_weather, fetch_webpage, get_stock_price, calculator]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 4. Nodes
# -------------------
def build_system_prompt() -> str:
    # Rebuilt on EVERY call so the model always knows the real current date/time.
    now = datetime.now(ZoneInfo(TIMEZONE))
    return (
        "You are a helpful assistant with access to live tools.\n"
        f"Current date and time: {now.strftime('%A, %d %B %Y, %I:%M %p')} ({TIMEZONE}).\n\n"
        "Rules for real-time knowledge:\n"
        "- Your training data is outdated. For anything that could have changed "
        "(news, prices, weather, sports, people's roles, software versions, 'latest', 'current', 'today'), "
        "use a tool BEFORE answering - do not answer from memory.\n"
        "- Use news_search for recent events, web_search for general lookups, "
        "get_weather for weather, get_stock_price for stocks, get_current_datetime for date/time.\n"
        "- If search snippets are thin, use fetch_webpage on the best URL to read details.\n"
        "- Include the year in search queries when relevant, and mention source names or URLs in your answer.\n"
        "- If tools return nothing useful, say so honestly instead of guessing.\n"
        "- Do not use tools for timeless knowledge or simple chit-chat."
    )


def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    # System prompt is injected per call and NOT saved into the checkpointed state.
    messages = [SystemMessage(content=build_system_prompt())] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 5. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Helper
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)