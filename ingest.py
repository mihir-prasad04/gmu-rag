import os
import glob
import chromadb
from chromadb.utils import embedding_functions

def load_and_chunk_documents(data_dir):
    chunks = []
    metadata = []
    
    # Look for all .txt files in your data directory
    file_paths = glob.glob(os.path.join(data_dir, "*.txt"))
    
    if not file_paths:
        print(f"⚠️ No text files found in '{data_dir}'. Check your folder path!")
        return [], []

    for path in file_paths:
        filename = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
            
            # Simple Cleaning: Clean up excessive spacing/newlines
            cleaned_text = " ".join(text.split())
            
            # Chunking Strategy: ~400 character chunks with 50 character overlap
            chunk_size = 400
            overlap = 50
            
            start = 0
            while start < len(cleaned_text):
                end = start + chunk_size
                chunk = cleaned_text[start:end]
                
                chunks.append(chunk)
                metadata.append({"source": filename})

                start += (chunk_size - overlap)  # Move the window forward by chunk_size minus overlap
                
                # Slide the window forward by chunk_size minus overlap
                start += (chunk_size - overlap)
                
    return chunks, metadata

def build_vector_store():
    print("🔄 Processing documents and building your vector store...")
    chunks, metadata = load_and_chunk_documents("data/raw_documents")
    
    if not chunks:
        print("❌ Ingestion stopped because no chunks were generated.")
        return

    # Initialize local ChromaDB storage
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Use the project's recommended sentence-transformers model (runs locally for free!)
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    # Create or open the collection
    collection = chroma_client.get_or_create_collection(
        name="unofficial_guide", 
        embedding_function=sentence_transformer_ef
    )
    
    # Generate unique IDs for each text chunk
    ids = [f"id_{i}" for i in range(len(chunks))]
    
    # Add chunks, their source info, and IDs to the vector database
    collection.add(
        documents=chunks,
        metadatas=metadata,
        ids=ids
    )
    print(f"✅ Success! Processed {len(chunks)} chunks and saved them to your local database folder ('./chroma_db').")

if __name__ == "__main__":
    build_vector_store()