from re import search

from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
MODEL = "gemma4:12b"

load_dotenv()

print("---- Initializing components ---------")
embeddings = OllamaEmbeddings(model="nomic-embed-text",  base_url=os.environ.get("OLLAMA_URL"))
llm = ChatOllama(model=MODEL, base_url=os.environ.get("OLLAMA_URL"))
vectorstore = PineconeVectorStore(index_name=os.environ['INDEX_NAME'], embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context: 
    {context} 
    
    Question:{question} 
    Provide a detailed answer.
    """
)


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_withou_lcel(query: str):
    """
    Simple retrieval chain without LCEL. Manually retrieves docuemnts, formats them and generates a response.
    """
    docs = retriever.invoke(query)
    context = format_docs(docs)
    message = prompt_template.format_messages(context=context, question=query)
    response = llm.invoke(message)
    return response.content



if __name__ == "__main__":
    print("Retrieving")

    #Query
    query = "What is Pinecone in machine learning in 100 words."
    print(retrieval_chain_withou_lcel(query=query))


