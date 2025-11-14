import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

project_root = Path(__file__).parent.parent
load_dotenv(dotenv_path=project_root / '.env')

INDEX_DIR = "faiss_index_directory"
vectorstore = None

try:
    print("📦 Loading local embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    if os.path.exists(INDEX_DIR):
        vectorstore = FAISS.load_local(
            INDEX_DIR, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        print("✅ FAISS index loaded with local embeddings")
    else:
        print("⚠️ FAISS index not found. Run utils/rag_builder.py first")
except Exception as e:
    print(f"❌ Error loading RAG: {e}")

@tool("knowledge_base_lookup")
def knowledge_base_lookup(query: str) -> str:
    """Performs semantic search on the FAISS index."""
    if vectorstore:
        retrieved_docs = vectorstore.similarity_search(query, k=3)
        context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
        
        if context:
            return f"CONTEXT from Knowledge Base:\n{context}"
    
    if "pricing" in query.lower():
        return "CONTEXT: Basic pricing info available. Check knowledge base."
    
    return "No specific context found."


@tool("send_email_reply")
def send_email_reply(recipient: str, subject: str, body: str) -> str:
    """Simulate sending email."""
    print("\n--- 📧 SENDING EMAIL ---")
    print(f"To: {recipient}")
    print(f"Subject: Re: {subject}")
    print("-" * 30)
    print(body)
    print("-" * 30)
    
    return f"Email sent to {recipient}"