import streamlit as st
import re
import os
from datetime import datetime
from typing import List, Dict, Any

# import numexpr as ne
# from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.utilities import WikipediaAPIWrapper


from agent import (
    agent, 
    calculator, 
    wikipedia_search, 
    current_datetime,
    MATH_PATTERN, 
    FACT_PATTERN
)



# Допоміжна функція: витягти текст з повідомлення 
def extract_content(msg) -> tuple[str, str]:
    """Повертає (role, text) з LangChain-об'єкта або словника."""
    if isinstance(msg, dict):
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
    else:
        role = "user" if msg.__class__.__name__ == "HumanMessage" else "assistant"
        content = msg.content

    if isinstance(content, list):
        content = next(
            (b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"),
            str(content)
        )
    return role, str(content)



# ─── Streamlit UI ────────────────────────────────────────────────────
st.set_page_config(page_title="NovaChat", page_icon="🤖")
st.title("🤖 NovaChat")
st.caption("AI-асистент з калькулятором, датою/часом та Wikipedia")

# Ініціалізація стану
if "messages" not in st.session_state:
    st.session_state.messages = []  # завжди зберігаємо як list[dict]

# Кнопка скидання контексту
if st.button("🔄 Скинути контекст"):
    st.session_state.messages = []
    st.rerun()

# Відображення історії
for msg in st.session_state.messages:
    role, content = extract_content(msg)
    with st.chat_message(role):
        st.write(content)

# Поле вводу
if user_input := st.chat_input("Введіть повідомлення..."):

    # Показуємо повідомлення користувача
    with st.chat_message("user"):
        st.write(user_input)

    # Додаємо у історію як словник
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Думаю..."):

            # Прямий виклик calculator
            if MATH_PATTERN.fullmatch(user_input):
                response = calculator.invoke({"expression": user_input})

            # Прямий виклик wikipedia_search
            elif FACT_PATTERN.match(user_input):
                response = wikipedia_search.invoke({"query": user_input})

            # Через агента
            else:
                result_state = agent.invoke({"messages": st.session_state.messages})

                # Конвертуємо всі повідомлення назад у прості словники
                normalized = []
                for m in result_state["messages"]:
                    r, c = extract_content(m)
                    normalized.append({"role": r, "content": c})

                st.session_state.messages = normalized
                response = normalized[-1]["content"]

        st.write(response)

    # Якщо відповідь була через calculator або wikipedia — дописуємо в історію
    if MATH_PATTERN.fullmatch(user_input) or FACT_PATTERN.match(user_input):
        st.session_state.messages.append({"role": "assistant", "content": response})