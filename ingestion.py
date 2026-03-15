import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
load_dotenv()

if __name__== "__main__":
        print('ingesting..')
        print(os.environ["PINECONE_APIKEY"])
        loader = TextLoader('./Resources/mediumblog1.txt',encoding="utf-8")
        document =loader.load()
        text_splitter= CharacterTextSplitter(chunk_size=1000,chunk_overlap=0)
