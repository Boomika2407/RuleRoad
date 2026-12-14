import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PDF_PATH = "TN traffic rules.pdf"
VECTOR_STORE_PATH = "faiss_index"

def ingest():
    with pdfplumber.open(PDF_PATH) as pdf:
        full_text = "\n".join(page.extract_text() or "" for page in pdf.pages)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.create_documents([full_text])

    print(f"Total chunks: {len(chunks)}")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_STORE_PATH)
    print(f"Vector store saved to '{VECTOR_STORE_PATH}'")

if __name__ == "__main__":
    ingest()
