# LangGraph Assistant

A ChatGPT-style chatbot built with **LangGraph**, **LangChain**, and **Streamlit**. It searches the live web, reads recent news, checks weather and stock prices, and remembers every conversation across restarts.

**Live Demo:** https://langgraph-chatbot-wszm.onrender.com/

> The app is hosted on a free tier, so the first load after a period of inactivity can take 30 to 60 seconds while the server wakes up.

## Features

- **Real-time knowledge**: the current date and time are injected into every LLM call, and the model is instructed to use tools for anything time-sensitive instead of answering from memory.
- **Tool calling** with LangGraph's `ToolNode`:
  - `web_search`: live web search (Tavily if configured, otherwise DuckDuckGo)
  - `news_search`: latest news headlines
  - `get_current_datetime`: current date, time, and weekday
  - `get_weather`: current weather and 3-day forecast (Open-Meteo, no API key needed)
  - `fetch_webpage`: reads the full text of a URL found in search results
  - `get_stock_price`: latest stock quote (Alpha Vantage)
  - `calculator`: basic arithmetic
- **Persistent conversations**: threads are stored in SQLite through LangGraph's `SqliteSaver`.
- **Multi-thread sidebar**: start new chats and switch between past conversations.
- **Streaming responses** with a live tool-status indicator.
- **Custom dark UI** with suggestion cards on the welcome screen.

## Project Structure

```
.
├── streamlit_frontend_tool.py   # Streamlit frontend
├── langgraph_tool_backend.py    # LangGraph graph, tools, and checkpointer
├── requirements.txt
├── .python-version              # Pins the Python version for deployment
├── .env                         # API keys (not committed)
└── README.md
```

`chatbot.db` (SQLite chat history) is created automatically on first run.

## How It Works

```
START -> chat_node --(tool call?)--> tools --+
            ^                                |
            +--------------------------------+
            |
            +--(no tool call)--> END
```

1. `chat_node` prepends a fresh system prompt containing the current date and time, then calls the LLM.
2. If the LLM requests a tool, `ToolNode` runs it and returns the result to `chat_node`.
3. The loop continues until the LLM produces a final answer.
4. Every step is checkpointed to SQLite, keyed by `thread_id`.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Nikhil4511/LangGraph-Chatbot.git
cd LangGraph-Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key
ALPHAVANTAGE_API_KEY=your_alphavantage_key
TAVILY_API_KEY=your_tavily_key
APP_TIMEZONE=Asia/Kolkata
```

| Variable | Required | Notes |
|---|---|---|
| `OPENAI_API_KEY` | Yes | From the OpenAI platform |
| `ALPHAVANTAGE_API_KEY` | For stock prices | Free key from Alpha Vantage |
| `TAVILY_API_KEY` | Optional | Falls back to DuckDuckGo if unset |
| `APP_TIMEZONE` | Optional | Any IANA timezone, default `Asia/Kolkata` |

### 5. Start the app

```bash
streamlit run streamlit_frontend_tool.py
```

Open http://localhost:8501.

## Deploy on Render

1. Push the repository to GitHub.
2. Create a new **Web Service** on Render and connect the repository.
3. Set the following:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run streamlit_frontend_tool.py --server.port $PORT --server.address 0.0.0.0`
4. Add the environment variables from the table above in the Environment tab.
5. Keep a `.python-version` file (for example `3.12.8`) in the repository. Without it, Render may pick a very new Python version for which some packages have no prebuilt wheels, and the build fails.

Note: on the free tier the disk is temporary, so `chatbot.db` is reset on every restart or redeploy.

## Example Prompts

- What is the latest news on AI regulation?
- What is the weather in Delhi right now?
- What is the current price of AAPL?
- How many days are left until New Year?
- Explain how retrieval-augmented generation works

## Customization

- **Change the model:** edit `ChatOpenAI(model="gpt-4o-mini")` in `langgraph_tool_backend.py`.
- **Add a tool:** define a function with the `@tool` decorator and add it to the `tools` list.
- **Change assistant behavior:** edit `build_system_prompt()`.
- **Restyle the UI:** edit the `CUSTOM_CSS` block in the frontend.

## Security

Never commit your `.env` file. Recommended `.gitignore`:

```
.env
.venv/
__pycache__/
chatbot.db
```

If an API key was ever pushed to GitHub, rotate it immediately.

## Tech Stack

LangGraph, LangChain, Streamlit, OpenAI, SQLite, Render

## License

MIT
