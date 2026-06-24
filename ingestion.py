from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings


load_dotenv()
if __name__ == '__main__':
    loader = TextLoader("/Users/himanshu/PycharmProjects/langchain-course/mediumblog1.txt")
    document = loader.load()
    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"--- Created {len(texts)} chunks ---")
    embeddings = OllamaEmbeddings(model="nomic-embed-text",  base_url=os.environ.get("OLLAMA_URL"))
    print("Ingesting --------")
    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.environ['INDEX_NAME'])
    print("------ Finish --------")

