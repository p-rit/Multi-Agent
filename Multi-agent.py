import os
from typing import Annotated, List, TypedDict
from pydantic import BaseModel, Field
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# 1. SETUP AZURE OPENAI
# Replace with your actual Azure AI Foundry credentials
os.environ["AZURE_OPENAI_API_KEY"] = "8nFCjCLYNUcgUX4PVgEcNVrVDIiFmmB3lt2mTlgaNyuYh8Gy1sErJQQJ99CCACfhMk5XJ3w3AAAAACOGnZB9"
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://b3foundry26.openai.azure.com/"

llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1-mini", # Use your specific deployment name
    api_version="2024-12-01-preview",
    temperature=0
)

# 2. DEFINE STATE AND STRUCTURED SCHEMAS
class AgentState(TypedDict):
    job_description: str
    transcript: str
    skills: List[str]
    questions: List[str]
    evaluation: str
    recommendation: str

class AnalysisOutput(BaseModel):
    skills: List[str] = Field(description="List of extracted technical and soft skills")

class RecommendationOutput(BaseModel):
    decision: str = Field(description="HIRE, NO HIRE, or FOLLOW UP")
    reasoning: str = Field(description="Brief justification for the decision")

# 3. AGENT DEFINITIONS
def analyst_agent(state: AgentState):
    """Reads JD and extracts key competencies."""
    structured_llm = llm.with_structured_output(AnalysisOutput)
    prompt = f"Analyze this Job Description and extract key skills: {state['job_description']}"
    result = structured_llm.invoke(prompt)
    return {"skills": result.skills}

def designer_agent(state: AgentState):
    """Generates questions based on extracted skills."""
    prompt = f"Based on these skills: {state['skills']}, generate 3 targeted interview questions."
    response = llm.invoke(prompt)
    return {"questions": [response.content]}

def evaluator_agent(state: AgentState):
    """Scores transcript against requirements."""
    prompt = f"Evaluate this transcript: {state['transcript']} against these requirements: {state['skills']}."
    response = llm.invoke(prompt)
    return {"evaluation": response.content}

def recommender_agent(state: AgentState):
    """Produces structured final hiring recommendation."""
    structured_llm = llm.with_structured_output(RecommendationOutput)
    prompt = f"Based on this evaluation: {state['evaluation']}, provide a final decision."
    result = structured_llm.invoke(prompt)
    return {"recommendation": f"Decision: {result.decision} | Reasoning: {result.reasoning}"}

# 4. ORCHESTRATION LOGIC (LangGraph)
workflow = StateGraph(AgentState)

workflow.add_node("analyst", analyst_agent)
workflow.add_node("designer", designer_agent)
workflow.add_node("evaluator", evaluator_agent)
workflow.add_node("recommender", recommender_agent)

workflow.set_entry_point("analyst")
workflow.add_edge("analyst", "designer")
workflow.add_edge("designer", "evaluator")
workflow.add_edge("evaluator", "recommender")
workflow.add_edge("recommender", END)

# 5. MEMORY HANDLING
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# 6. DUMMY DATA EXAMPLE
dummy_jd = "Senior Python Dev: Must know FastAPI, Azure, and LLMs. 5+ years experience."
dummy_transcript = "Interviewer: Do you know FastAPI? Candidate: Yes, I built 3 production APIs with it last year using Azure Container Apps."

config = {"configurable": {"thread_id": "session_unique_id_123"}}
initial_input = {"job_description": dummy_jd, "transcript": dummy_transcript}

# EXECUTION
if __name__ == "__main__":
    print("--- Starting Multi-Agent Workflow ---\n")
    # Stream the steps for visibility
    for output in app.stream(initial_input, config):
        for node_name, result in output.items():
            print(f"Agent '{node_name}' processing complete.")
            for key, val in result.items():
                print(f"Result for {key}: {val}")
            print("-" * 30)
