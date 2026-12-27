import re
from typing import TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

load_dotenv()  # reads GROQ_API_KEY and TAVILY_API_KEY from .env

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
vector_store = Chroma(
    collection_name="web_research",
    embedding_function=embeddings,
    persist_directory="chroma_db",  # saved on disk
)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
web_search = TavilySearch(max_results=3)


# ---------- State ----------
class State(TypedDict):
    question: str
    queries: list
    docs: list
    answer: str
    feedback: str
    verified: bool
    attempts: int


def format_docs(docs):
    text = ""
    for i, doc in enumerate(docs, start=1):
        text += f"[{i}] {doc.page_content}\n\n"
    return text


# ---------- Nodes ----------
def plan_node(state: State):
    prompt = f"""Write 3 short search queries that help answer this question.
One query per line, nothing else.

Question: {state["question"]}"""
    reply = llm.invoke(prompt).content
    queries = [line.strip() for line in reply.split("\n") if line.strip()]
    return {"queries": queries[:3]}


def search_node(state: State):
    pages = {}
    for query in state["queries"]:
        response = web_search.invoke({"query": query})
        for item in response.get("results", []):
            pages[item["url"]] = Document(
                page_content=item["content"],
                metadata={"source": item["url"], "title": item["title"]},
            )

    vector_store.reset_collection()  # remove the previous question's results
    if pages:
        chunks = splitter.split_documents(list(pages.values()))
        vector_store.add_documents(chunks)
    return {}


def retrieve_node(state: State):
    found = {}
    for query in [state["question"]] + state["queries"]:
        for doc in retriever.invoke(query):
            found[doc.page_content] = doc  # removes duplicates
    return {"docs": list(found.values())}


def write_node(state: State):
    prompt = f"""Answer the question using only the sources below.
Put a citation like [1] after every claim.
If the sources do not contain the answer, say so.

Sources:
{format_docs(state["docs"])}
Question: {state["question"]}

Reviewer feedback on your last attempt: {state["feedback"]}"""
    answer = llm.invoke(prompt).content
    return {"answer": answer, "attempts": state["attempts"] + 1}


def verify_node(state: State):
    prompt = f"""Check that every claim in the answer is supported by the source it cites.
Reply with only PASS if all are supported.
Otherwise reply FAIL followed by what is wrong.

Sources:
{format_docs(state["docs"])}
Answer:
{state["answer"]}"""
    result = llm.invoke(prompt).content.strip()
    return {"verified": result.upper().startswith("PASS"), "feedback": result}


def check_result(state: State):
    if state["verified"] or state["attempts"] >= 2:
        return "end"
    return "retry"


# ---------- Graph ----------
graph = StateGraph(State)
graph.add_node("plan", plan_node)
graph.add_node("search", search_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("write", write_node)
graph.add_node("verify", verify_node)

graph.add_edge(START, "plan")
graph.add_edge("plan", "search")
graph.add_edge("search", "retrieve")
graph.add_edge("retrieve", "write")
graph.add_edge("write", "verify")
graph.add_conditional_edges("verify", check_result, {"retry": "write", "end": END})

agent = graph.compile()


# ---------- FastAPI ----------
app = FastAPI(title="Research & Citation Agent")


class Question(BaseModel):
    question: str


@app.post("/research")
def research(data: Question):
    result = agent.invoke(
        {"question": data.question, "feedback": "None", "attempts": 0}
    )

    if not result["docs"]:
        raise HTTPException(404, "No web results found.")

    citations = []
    for i, doc in enumerate(result["docs"], start=1):
        if re.search(rf"\[{i}\]", result["answer"]):
            citations.append(
                {
                    "number": i,
                    "title": doc.metadata["title"],
                    "url": doc.metadata["source"],
                    "text": doc.page_content,
                }
            )

    return {
        "answer": result["answer"],
        "verified": result["verified"],
        "citations": citations,
    }