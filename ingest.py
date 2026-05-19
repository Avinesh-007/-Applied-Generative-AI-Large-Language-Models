import os

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from pinecone import Pinecone

from config import *

def load_pdfs():
    documents = []

    for file in os.listdir():
        if file.endswith(".pdf"):

            loader = PyPDFLoader(file)

            docs = loader.load()

            documents.extend(docs)

    return documents

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks

def create_embeddings():

    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

def store_in_pinecone(chunks):

    embeddings = create_embeddings()

    pc = Pinecone(api_key=PINECONE_API_KEY)

    PineconeVectorStore.from_documents(
        chunks,
        embeddings,
        index_name=PINECONE_INDEX_NAME
    )

    print("Documents uploaded successfully!")

if __name__ == "__main__":

    print("Loading PDFs...")

    documents = load_pdfs()

    print(f"Loaded {len(documents)} pages")

    print("Splitting documents...")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    print("Uploading to Pinecone...")

    store_in_pinecone(chunks)