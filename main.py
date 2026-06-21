from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
import os
load_dotenv()

def main():
    tools = [TavilySearch()]
    llm = ChatOllama(model="gemma4:12b", base_url=os.environ.get("OLLAMA_URL"), temperature=0)
    agent = create_agent(model=llm, tools=tools)
    result = agent.invoke({"messages":HumanMessage(content="Find me 2 job openening for Senior SDET remote roles which require experience between 6yr to 8yrs and allow to work from anywhere.")})
    print(result)



if __name__ == "__main__":
    main()
