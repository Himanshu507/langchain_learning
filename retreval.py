from dotenv import load_dotenv
import os
from operator import itemgetter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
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


def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL
    :return: A chain that can be invoked with {"question":",,,,"}
    """
    retrieval_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving")

    #Query
    query = "What is Pinecone in machine learning in 50 words."
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print(f"\n Answer: - \n {result_with_lcel}")


