import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQA

from app.config import settings

# Folder where FAISS index will be stored
VECTOR_DB_PATH = settings.VECTOR_DB_PATH

self.llm = ChatOpenAI(
model=settings.OPENAI_MODEL,
temperature=0
)
splitter = RecursiveCharacterTextSplitter(
chunk_size=settings.CHUNK_SIZE,
chunk_overlap=settings.CHUNK_OVERLAP
)


class RAGService:

    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0
        )

    def process_pdf(self, pdf_path):
        """
        Load PDF, split text, create embeddings,
        and save FAISS vector database.
        """

        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        print(f"Pages Loaded: {len(documents)}")

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        print(f"Chunks Created: {len(chunks)}")

        # Create FAISS Vector Store
        vectorstore = FAISS.from_documents(
            chunks,
            self.embeddings
        )

        # Save locally
        vectorstore.save_local(VECTOR_DB_PATH)

        return {
            "status": "success",
            "pages": len(documents),
            "chunks": len(chunks)
        }

    def load_vectorstore(self):
        """
        Load saved FAISS index.
        """

        if not os.path.exists(VECTOR_DB_PATH):
            raise Exception(
                "Vector store not found. Upload a PDF first."
            )

        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        return vectorstore

    def ask_question(self, question):
        """
        Retrieve relevant chunks and generate answer.
        """

        vectorstore = self.load_vectorstore()

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_kwargs={
                    "k": 3
                }
            ),
            return_source_documents=True
        )

        result = qa_chain.invoke(
            {"query": question}
        )

        sources = []

        for doc in result["source_documents"]:
            page = doc.metadata.get("page", "Unknown")
            sources.append(f"Page {page + 1}")

        return {
            "answer": result["result"],
            "sources": list(set(sources))
        }