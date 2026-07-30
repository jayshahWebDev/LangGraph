from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from typing import TypedDict, Literal
from pydantic import BaseModel,Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class Sentiment(BaseModel):
    sentiment:Literal['Positive','Negative'] = Field(description="Sentiment of the review")


class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')

class ReviewState(TypedDict):

    review:str
    sentimate:Literal['Positive','Negative']
    diagnosis: dict
    response: str

def find_sentiment(state:ReviewState):
     prompt = f'For the following review find out the sentiment \n {state["review"]}'

     sentiment_model = model.with_structured_output(Sentiment)
     sentiment = sentiment_model.invoke(prompt).sentiment

     return {"sentimate":sentiment}


def check_sentiment(state:ReviewState):
    if state["sentimate"] == 'Positive':
        return "positive_response"
    else:
        return "diagnosis"


def positive_response(state:ReviewState):
    prompt = f'For the following review give a positive response \
        {state["review"]}'

    response = model.invoke(prompt).content

    return {"response":response}


def diagnosis(state:ReviewState):
    prompt = f"""Diagnose this negative review:\n\n{state['review']}\n"
    "Return issue_type, tone, and urgency.
"""

    diagnosis_model = model.with_structured_output(DiagnosisSchema)
    diagnosis = diagnosis_model.invoke(prompt)

    return {"diagnosis":diagnosis.model_dump()}


def negative_response(state: ReviewState):

    diagnosis = state['diagnosis']

    prompt = f"""You are a support assistant.
The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', and marked urgency as '{diagnosis['urgency']}'.
Write an empathetic, helpful resolution message.
"""
    response = model.invoke(prompt).content

    return {'response': response}    

graph = StateGraph(ReviewState)

graph.add_node("find_sentiment",find_sentiment)
graph.add_node("positive_response",positive_response)
graph.add_node("diagnosis",diagnosis)
graph.add_node("negative_response",negative_response)


graph.add_edge(START,"find_sentiment")

graph.add_conditional_edges("find_sentiment",check_sentiment)

graph.add_edge("find_sentiment","positive_response")
graph.add_edge("positive_response",END)

graph.add_edge("find_sentiment","diagnosis")
graph.add_edge("diagnosis","negative_response")
graph.add_edge("negative_response",END)

workflow = graph.compile()

intial_state = {
    "review":"I’ve been trying to log in for over an hour now, and the app keeps freezing on the authentication screen. I even tried reinstalling it, but no luck. This kind of bug is unacceptable, especially when it affects basic functionality."
}

print(workflow.invoke(intial_state))