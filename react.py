import asyncio
import os
import ssl
from typing import List
import certifi
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilySearch

load_dotenv()

@tool
def triple(num: float) -> float:
    """ :param num: a number to triple
        :returns: the triplet of the input number
    """
    return float(num) * 3

tools = [TavilySearch(max_results=1), triple]
llm = ChatOllama(model=os.environ.get("OLLAMA_MODEL"), base_url=os.environ.get("OLLAMA_URL")).bind_tools(tools=tools)


