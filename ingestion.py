import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()

if __name__== "__main__":
        print('ingesting..')
        print(os.environ["PINECONE_API_KEY"])
        loader = TextLoader('./Resources/mediumblog1.txt',encoding="utf-8")
        document =loader.load()
        text_splitter= CharacterTextSplitter(chunk_size=1000,chunk_overlap=0)
        texts = text_splitter.split_documents(document)
        print(f'created {len(texts)} chunks!')
        embeddings=   OpenAIEmbeddings()
        PineconeVectorStore.from_documents(texts,embeddings,index_name=os.environ["INDEX_NAME"])
        print('Ingestion completed')