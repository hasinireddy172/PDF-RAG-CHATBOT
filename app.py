import asyncio

try:
    asyncio.get_event_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)


import os
from dotenv import load_dotenv

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
GoogleGenerativeAIEmbeddings,
ChatGoogleGenerativeAI
)

from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient

from langchain.chains import RetrievalQA

load_dotenv()


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


st.set_page_config(
page_title="PDF RAG Chatbot",
page_icon="📚"
)

st.title("📚 PDF RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file:

    os.makedirs(
        "uploaded_pdfs",
        exist_ok=True
    )

    pdf_path = os.path.join(
        "uploaded_pdfs",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Loading PDF..."):

        loader = PyPDFLoader(pdf_path)

        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(
            pages
        )

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )

        qdrant = QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            url="http://localhost:6333",
            collection_name="pdf_collection"
        )

        retriever = qdrant.as_retriever()

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )

        st.success("PDF Indexed Successfully")

        query = st.text_input(
            "Ask Question From PDF"
        )

        if query:

            with st.spinner("Generating Answer..."):

                result = qa_chain.invoke(
                    {"query": query}
                )

                st.subheader("Answer")

                st.write(result["result"])