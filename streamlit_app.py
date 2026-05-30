"""Streamlit chat UI for the customer service data analyst agent."""

from __future__ import annotations

import streamlit as st

from src.agent import CustomerServiceAgent
from src.config import ConfigurationError

st.set_page_config(page_title="Customer Service Analyst Agent", layout="wide")


def get_agent() -> CustomerServiceAgent | None:
    """Create and cache the agent for this Streamlit process."""

    if "agent" not in st.session_state:
        try:
            st.session_state.agent = CustomerServiceAgent()
        except ConfigurationError as exc:
            st.error(str(exc))
            return None
    return st.session_state.agent


def history_key(session_id: str, user_id: str) -> str:
    """Return a Streamlit session-state key for visible chat history."""

    return f"chat_history::{session_id}::{user_id}"


def render_reasoning(reasoning_steps: list[dict]) -> None:
    """Render agent reasoning steps in a compact expandable block."""

    with st.expander("Reasoning steps", expanded=False):
        for index, step in enumerate(reasoning_steps, start=1):
            st.markdown(f"**{index}. {step.get('title', 'Step')}**")
            detail = str(step.get("detail", ""))
            if step.get("kind") in {"tool_call", "observation", "memory", "profile"}:
                st.code(detail)
            else:
                st.markdown(detail)


st.title("Customer Service Data Analyst Agent")

with st.sidebar:
    st.header("Session")
    session_id = st.text_input("Session ID", value="default")
    user_id = st.text_input("User ID", value=session_id)

    if st.button("Clear visible chat"):
        st.session_state[history_key(session_id, user_id)] = []
        st.rerun()

    st.caption(
        "Changing the session ID switches LangGraph checkpoint memory. "
        "Changing the user ID switches profile memory."
    )

agent = get_agent()
if agent is None:
    st.stop()

key = history_key(session_id, user_id)
if key not in st.session_state:
    st.session_state[key] = []

for message in st.session_state[key]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("reasoning_steps"):
            render_reasoning(message["reasoning_steps"])

prompt = st.chat_input("Ask about the customer service dataset")

if prompt:
    st.session_state[key].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing dataset..."):
            result = agent.invoke(prompt, session_id=session_id, user_id=user_id)
        st.markdown(result["answer"])
        render_reasoning(result["reasoning_steps"])

    st.session_state[key].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "reasoning_steps": result["reasoning_steps"],
        }
    )
