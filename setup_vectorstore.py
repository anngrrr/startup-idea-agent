import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import pandas as pd

load_dotenv()


def setup_vectorstore(csv_path: str, persist_directory: str = "./chroma_db") -> Chroma:
    """
    Load data from CSV, create documents and save them to Chroma.
    """
    # Load data
    df = pd.read_csv(csv_path, usecols=['long_description'])
    df = df.drop_duplicates()
    df = df.dropna(subset=['long_description'])
    
    # Create documents
    docs = [Document(page_content=row['long_description']) for _, row in df.iterrows()]
    
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Create and save vectorstore
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=OpenAIEmbeddings(),
        persist_directory=persist_directory
    )
    
    print(f"Vectorstore created and saved to {persist_directory}")
    return vectorstore


if __name__ == "__main__":
    setup_vectorstore("./data/2023-07-13-yc-companies.csv")
