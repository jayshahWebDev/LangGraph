from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.checkpoint.memory import MemorySaver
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

checkpoint = MemorySaver()

graph = StateGraph(ChatState) 

graph.add_node("chat_node",chat_node)

graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)

chatflow = graph.compile(checkpointer=checkpoint)

config = {"configurable":{"thread_id":"1"}}

while True:
    userInput = input("You: ")
    if userInput == 'exit':
        break
    result = chatflow.invoke({"chatHistory":[HumanMessage(content=userInput)]},config=config)
    print("Bot: ",result["chatHistory"][-1].content[0]['text'])
   