from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict
from pydantic import BaseModel,Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class Rating(BaseModel):
    score: float = Field(description="Rating score between 1 and 10")

# CREATE STATE
class blogState(TypedDict):
    topic:str
    outline:str
    article:str
    rating:Rating



def create_outline(state:blogState) -> blogState:
    topic = state['topic']

    prompt = f'Generate a detailed outline for a blog on the topic - {topic}'

    state['outline'] = model.invoke(prompt).content

    return state

def create_article(state:blogState) -> blogState:
    prompt = f'Write a detailed blog on the title - {state['topic']} using the follwing outline \n {state['outline']}'

    state['article'] = model.invoke(prompt).content

    return state


def rate_article(state:blogState) -> blogState:
    prompt = f'on the basis of this topic - {state['topic']} we write this article - {state['article']} so now your task is rate this article between 1 to 10 so i know i can post it or not'

    rating_model = model.with_structured_output(Rating)

    state['rating']=rating_model.invoke(prompt).score    

    return state

# CREATE GRAPH
graph = StateGraph(blogState)

# ADD NODES
graph.add_node("create_outline",create_outline)
graph.add_node("create_article",create_article)
graph.add_node("rate_article",rate_article)

# ADD EDGES
graph.add_edge(START,'create_outline')
graph.add_edge('create_outline','create_article')
graph.add_edge('create_article','rate_article')
graph.add_edge('rate_article',END)

# COMPILE GRAPH

workflow = graph.compile()

# EXECUTE GRAPH

intial_state = {"topic":'Rise of AI in India'}

result = workflow.invoke(intial_state)

print(result)