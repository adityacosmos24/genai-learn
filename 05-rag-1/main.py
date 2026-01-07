from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

#step 1 -> load the data
file_path = Path(__file__).parent/"./nodejs.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

#step 2 -> chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

split_docs=text_splitter.split_documents(documents=docs)

#step 3 -> vector embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
)


