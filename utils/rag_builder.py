import os
import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings  # ← Local embeddings
from dotenv import load_dotenv

# Load environment
project_root = Path(__file__).parent.parent
env_path = project_root / '.env'
load_dotenv(dotenv_path=env_path)

print(f"🔍 Looking for .env at: {env_path}")
print(f"📁 .env exists: {env_path.exists()}")

def build_faiss_index(file_path: str, index_dir: str = "faiss_index_directory", 
                      chunk_size: int = 500, chunk_overlap: int = 100):
    """
    Loads a document (PDF or TXT), splits it, embeds the chunks, and saves the FAISS index.
    Uses local HuggingFace embeddings (no API needed).
    """
    
    print("\n" + "="*70)
    print("🚀 STARTING RAG INDEX BUILDER (LOCAL MODE)")
    print("="*70)
    

    print("\n📦 Step 1: Initializing Local Embedding Model...")
    print("   Model: sentence-transformers/all-MiniLM-L6-v2")
    print("   (First run will download ~80MB model)")
    
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("✅ Local embedding model initialized successfully")
        print("   ✨ No API calls - Unlimited usage!")
    except Exception as e:
        print(f"❌ Error initializing embeddings: {e}")
        print("   Run: pip install sentence-transformers")
        return False


    print(f"\n📄 Step 2: Loading file from {file_path}...")
    if not os.path.exists(file_path):
        print(f"❌ Error: {file_path} not found.")
        return False
    
    try:
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            print("   File type: PDF")
            loader = PyPDFLoader(file_path)
        elif file_extension == '.txt':
            print("   File type: TXT")
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            print(f"❌ Unsupported file type: {file_extension}")
            return False
        
        documents = loader.load()
        total_chars = sum(len(doc.page_content) for doc in documents)
        print(f"✅ Successfully loaded {len(documents)} document(s)")
        print(f"   Total content size: {total_chars:,} characters")
        
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return False


    print(f"\n✂️  Step 3: Splitting documents into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split document into {len(chunks)} chunks")
    
    if chunks:
        print(f"\n📝 Sample chunk preview:")
        print("-" * 70)
        sample_text = chunks[0].page_content[:200]
        print(sample_text + ("..." if len(chunks[0].page_content) > 200 else ""))
        print("-" * 70)

    print(f"\n🔄 Step 4: Creating embeddings and building FAISS index...")
    print("   (Processing locally - no API limits!)")
    
    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        print("✅ FAISS vector store created successfully")
    except Exception as e:
        print(f"❌ Error creating FAISS index: {e}")
        return False
    
    print(f"\n💾 Step 5: Saving index to {index_dir}/...")
    try:
        vectorstore.save_local(index_dir)
        print(f"✅ Successfully saved FAISS index")
    except Exception as e:
        print(f"❌ Error saving index: {e}")
        return False
    
    print("\n" + "="*70)
    print("🎉 RAG INDEX BUILD COMPLETE!")
    print("="*70)
    print(f"\n📊 Summary:")
    print(f"   - File Path: {file_path}")
    print(f"   - File Type: {file_extension.upper()}")
    print(f"   - Documents Loaded: {len(documents)}")
    print(f"   - Chunks Created: {len(chunks)}")
    print(f"   - Embedding Model: Local (HuggingFace)")
    print(f"   - Index Location: {index_dir}/")
    print(f"   - API Calls Used: 0 (100% Local)")
    print("\n✅ You can now run: python src/main.py")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    print("\n" + "="*70)
    print("📚 RAG INDEX BUILDER - LOCAL MODE (No API)")
    print("="*70)
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        print("\n📁 Available options:")
        print("   1. Use default TXT: data/pricing.txt")
        print("   2. Use default PDF: data/pricing.pdf")
        print("   3. Enter custom file path")
        
        choice = input("\n👉 Choose option (1, 2, or 3): ").strip()
        
        if choice == "3":
            file_path = input("\n📄 Enter file path: ").strip()
        elif choice == "2":
            Path("data").mkdir(exist_ok=True)
            file_path = "data/pricing.pdf"
        else:
            Path("data").mkdir(exist_ok=True)
            file_path = "data/pricing.txt"
    
    # Get other settings
    index_dir = input("\n💾 Index directory (default='faiss_index_directory'): ").strip() or "faiss_index_directory"
    
    use_custom = input("\n✂️  Custom chunk settings? (y/n): ").strip().lower() == 'y'
    if use_custom:
        try:
            chunk_size = int(input("   Chunk size (500): ").strip() or "500")
            chunk_overlap = int(input("   Chunk overlap (100): ").strip() or "100")
        except:
            chunk_size, chunk_overlap = 500, 100
    else:
        chunk_size, chunk_overlap = 500, 100
    
    if not os.path.exists(file_path):
        print(f"\n❌ ERROR: {file_path} not found!\n")
        sys.exit(1)
    
    success = build_faiss_index(file_path, index_dir, chunk_size, chunk_overlap)
    
    if not success:
        sys.exit(1)