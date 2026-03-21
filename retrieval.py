import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI ,OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
print ('Initializing components...')

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI( model="gpt-5-nano")

vectorstore= PineconeVectorStore (index_name= os.environ["INDEX_NAME"],embedding=embeddings)
retreiver =vectorstore.as_retriever (search_kwargs={"K":3})

prompt_tempate = ChatPromptTemplate.from_template(
"""
Answer the question based only on following context : {context}
Quesion: {question}
Provide detailed answer:

"""
)

def create_retrieval_chain_with_lcel():
        """
        Create retrieval chain usin gLCEL (langchain expression langugage).
        return a chain that ca bne invoked with {"question":"..."}
        """

        retrieval_chain = (
              RunnablePassthrough.assign(
              context=itemgetter("question") | retreiver | format_docs      
              )
              | prompt_tempate 
              | format_docs
              |llm |
              StrOutputParser()

        )

def format_docs(docs):
        """format retreived document into stingle string."""
        return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query:str):
    """
    Simple retrieval chain withou LCEL.
    Manuall retrieves documents ,formats them and generates a response.

    Limitations:
    - Manual step by step execution
    - No built in streamign support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error -prone
    """
    docs = retreiver.invoke(query)

    context = format_docs(docs)

    messages = prompt_tempate.format_messages(context=context, question=query)

    response = llm .invoke(messages)

if __name__ =="__main__":
    print('retrieveing:')
    query = "What  is pinecone in Machine learning?"
    #===================
    # Option 0: Raw invocation without RAG
    #===================
    # print('Implemtnation 0 : Raw LLM invocation (without RAG)')
    # result_raw = llm.invoke([HumanMessage(content=query)])
    # print(f'Answer:\n')
    # print(result_raw.content)

    #===================
    # Option 1: use implementation without LCEL
    #===================
    # print('Implemetnation 1 : Implementation without LCEL. \n')
    # result_without_lcel = retrieval_chain_without_lcel(query)
    # print(f'Answer:\n')
    # print(result_raw.content)
    #===================
    # Option 2: use implementation with LCEL
    #===================
    print('Implemetnation 2 : Implementation with LCEL. \n')
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question":query})
    print(f'Answer:\n')
    print(result_with_lcel.content)
 