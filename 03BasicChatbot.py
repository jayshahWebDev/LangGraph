from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, BaseMessage
from typing import TypedDict, Annotated
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class ChatState(TypedDict):

    chatHistory:Annotated[list[BaseMessage],add_messages]



def chat_node(state:ChatState):

    message = state['chatHistory']

    response = llm.invoke(message)

    return {'chatHistory':[response]}



graph = StateGraph(ChatState) 

graph.add_node("chat_node",chat_node)

graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)

chatflow = graph.compile()

result = chatflow.invoke({"chatHistory":HumanMessage(content='What is the capital of india')})

print(result)