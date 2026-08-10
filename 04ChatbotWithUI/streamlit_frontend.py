import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_backend import chatflow

CONFIG = {'configurable': {'thread_id': 'thread-1'}}

user_input = st.chat_input("Type here....")

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)


    result = chatflow.invoke({"chatHistory":[HumanMessage(content=user_input)]},config=CONFIG)
    assistant_message = result["chatHistory"][-1].content[0]['text']

    print(assistant_message)
    st.chat_message("assistant").write(assistant_message)
    st.session_state["message_history"].append({"role": "assistant", "content": assistant_message})