import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_tool_backend import chatbot, retrieve_all_threads

# ========================= Page config =========================
st.set_page_config(page_title="LangGraph Assistant", layout="wide")

# ========================= Custom CSS ==========================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #1b1b1d;
    --sidebar: #141415;
    --surface: #242427;
    --surface-2: #2c2c30;
    --border: #2f2f34;
    --text: #e8e8ea;
    --muted: #8b8b93;
    --accent: #6c8cff;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
.stApp { background: var(--bg); color: var(--text); }

/* ---------- Hide default Streamlit chrome ---------- */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 800px; padding-top: 2.5rem; padding-bottom: 9rem; }

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: #3a3a40; border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] > div { padding-top: 1.25rem; }

.brand { display: flex; align-items: center; gap: 0.6rem; padding: 0.25rem 0.5rem 1.1rem; }
.brand-mark {
    width: 26px; height: 26px; border-radius: 7px;
    background: linear-gradient(135deg, #6c8cff 0%, #4a63d9 100%);
}
.brand-name { font-size: 0.98rem; font-weight: 600; letter-spacing: 0.01em; color: var(--text); }
.sidebar-label {
    font-size: 0.7rem; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); padding: 1.1rem 0.6rem 0.4rem;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    justify-content: flex-start;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    color: #c9c9ce;
    border-radius: 8px;
    padding: 0.5rem 0.7rem;
    font-size: 0.88rem;
    font-weight: 400;
    box-shadow: none;
    transition: background 0.15s ease, color 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button p {
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; width: 100%; text-align: left;
}
section[data-testid="stSidebar"] .stButton > button:hover { background: var(--surface); color: var(--text); }

/* active conversation */
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
}

/* new chat button */
.st-key-new_chat button {
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-weight: 500 !important;
    margin-bottom: 0.25rem;
}
.st-key-new_chat button:hover { background: var(--surface) !important; border-color: #3d3d44 !important; }

/* ---------- Chat messages ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: 0.6rem 0; gap: 0.75rem; }

[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] { display: none; }

/* user: right aligned bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { flex-direction: row-reverse; }

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 16px 16px 4px 16px;
    padding: 0.75rem 1.1rem;
    max-width: 75%;
    width: fit-content;
    flex: 0 1 auto;
}

/* assistant: left aligned, plain */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
    background: transparent;
    max-width: 100%;
    padding: 0.15rem 0;
}

[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li { font-size: 0.95rem; line-height: 1.75; color: var(--text); }
[data-testid="stChatMessageContent"] p { margin-bottom: 0.7rem; }

/* code */
[data-testid="stChatMessageContent"] code {
    font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
    font-size: 0.84rem;
    background: #2a2a2e;
    border-radius: 5px;
    padding: 0.12rem 0.38rem;
    color: #d6d9ff;
}
[data-testid="stChatMessageContent"] pre {
    background: #121214 !important;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
}
[data-testid="stChatMessageContent"] pre code { background: transparent; padding: 0; color: #d4d4d8; }

/* tables */
[data-testid="stChatMessageContent"] table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
[data-testid="stChatMessageContent"] th,
[data-testid="stChatMessageContent"] td { border: 1px solid var(--border); padding: 0.45rem 0.7rem; }
[data-testid="stChatMessageContent"] th { background: var(--surface); }

/* tool status panel */
[data-testid="stStatus"], details[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 0.85rem;
}

/* ---------- Chat input ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: var(--bg); }
[data-testid="stBottom"] > div::after {
    content: "The assistant can make mistakes. Verify important information.";
    display: block; text-align: center; font-size: 0.72rem; color: var(--muted); padding: 0.55rem 0 0.9rem;
}
[data-testid="stChatInput"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.25);
    transition: border-color 0.15s ease;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); }
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text);
    font-size: 0.95rem;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted); }

/* ---------- Welcome screen ---------- */
.welcome { text-align: center; margin-top: 16vh; margin-bottom: 2.2rem; }
.welcome h1 { font-size: 1.9rem; font-weight: 600; letter-spacing: -0.01em; margin: 0; color: var(--text); }
.welcome p { margin: 0.6rem 0 0; font-size: 0.97rem; color: var(--muted); }

/* suggestion cards (main-area buttons) */
[data-testid="stMain"] .stButton > button,
section.main .stButton > button {
    background: var(--surface);
    border: 1px solid var(--border);
    color: #cfcfd4;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    min-height: 92px;
    font-size: 0.86rem;
    line-height: 1.5;
    text-align: left;
    justify-content: flex-start;
    align-items: flex-start;
    transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stMain"] .stButton > button:hover,
section.main .stButton > button:hover { background: var(--surface-2); border-color: #44444c; color: var(--text); }
[data-testid="stMain"] .stButton > button p { text-align: left; white-space: normal; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SUGGESTIONS = [
    "Explain how retrieval-augmented generation works",
    "Create a four-week study plan for machine learning",
    "Compare SQL and NoSQL databases with examples",
]


# =========================== Utilities ===========================
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def to_text(content) -> str:
    """AIMessage.content can be a list of parts for some models -> flatten to a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def short_title(text: str, limit: int = 30) -> str:
    text = " ".join(text.split())
    return text[:limit].rstrip() + "..." if len(text) > limit else text


def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def messages_to_history(messages):
    """Keep only Human messages and non-empty AI messages (skip ToolMessage / tool-call turns)."""
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": to_text(msg.content)})
        elif isinstance(msg, AIMessage):
            text = to_text(msg.content).strip()
            if text:
                history.append({"role": "assistant", "content": text})
    return history


def get_thread_title(thread_id: str) -> str:
    titles = st.session_state["thread_titles"]
    if thread_id in titles:
        return titles[thread_id]

    title = "New conversation"
    try:
        for msg in load_conversation(thread_id):
            if isinstance(msg, HumanMessage):
                title = short_title(to_text(msg.content))
                break
    except Exception:
        pass

    if title != "New conversation":
        titles[thread_id] = title
    return title


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = [str(t) for t in retrieve_all_threads()]

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark"></div>'
        '<div class="brand-name">LangGraph Assistant</div></div>',
        unsafe_allow_html=True,
    )

    if st.button("+  New chat", key="new_chat", use_container_width=True):
        reset_chat()
        st.rerun()

    st.markdown('<div class="sidebar-label">Recent</div>', unsafe_allow_html=True)

    for tid in st.session_state["chat_threads"][::-1]:
        is_active = tid == st.session_state["thread_id"]
        if st.button(
            get_thread_title(tid),
            key=f"thread_{tid}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = messages_to_history(load_conversation(tid))
            st.rerun()

# ============================ Main UI ============================
suggestion_prompt = None

if not st.session_state["message_history"]:
    st.markdown(
        '<div class="welcome"><h1>How can I help you today?</h1>'
        "<p>Ask a question, analyze data, or work through a problem step by step.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(SUGGESTIONS))
    for i, (col, text) in enumerate(zip(cols, SUGGESTIONS)):
        if col.button(text, key=f"suggestion_{i}", use_container_width=True):
            suggestion_prompt = text

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed_input = st.chat_input("Message the assistant")
user_input = typed_input or suggestion_prompt

if user_input:
    if not st.session_state["message_history"]:
        st.session_state["thread_titles"][st.session_state["thread_id"]] = short_title(user_input)

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", None) or "tool"
                    label = f"Running tool: {tool_name}"
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(label, expanded=True)
                    else:
                        status_holder["box"].update(label=label, state="running", expanded=True)

                elif isinstance(message_chunk, AIMessage):
                    text = to_text(message_chunk.content)
                    if text:
                        yield text

        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as e:
            ai_message = f"Something went wrong while generating a response: {e}"
            st.error(ai_message)

        if status_holder["box"] is not None:
            status_holder["box"].update(label="Tool run complete", state="complete", expanded=False)

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
    st.rerun()