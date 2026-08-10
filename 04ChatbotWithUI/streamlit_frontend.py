import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_backend import chatflow

CONFIG = {'configurable': {'thread_id': 'thread-1'}}

def extract_text(message_chunk):
    content = message_chunk.content
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        if len(content) > 0 and isinstance(content[0], dict) and 'text' in content[0]:
            return content[0]['text']
    return ""

user_input = st.chat_input("Type here....")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    ai_message = st.write_stream(
            extract_text(message_chunk) for message_chunk, metadata in chatflow.stream(
                {'chatHistory': [HumanMessage(content=user_input)]},
                config= CONFIG,
                stream_mode= 'messages'
            )
        )

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})