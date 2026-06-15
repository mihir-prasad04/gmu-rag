import os
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv

# Load the API key from your .env file
load_dotenv()

def ask_unofficial_guide(question):
    # 1. Connect to your local ChromaDB vector store
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    collection = chroma_client.get_collection(
        name="unofficial_guide", 
        embedding_function=sentence_transformer_ef
    )
    
    # 2. Search the database for the top 3 most relevant text chunks (Top-K = 3)
    results = collection.query(
        query_texts=[question],
        n_results=3
    )
    
    # Extract the text snippets and their matching file names
    retrieved_chunks = results['documents'][0]
    metadata_list = results['metadatas'][0]
    
    # Combine chunks into one cohesive context block for the LLM
    context = "\n\n".join(retrieved_chunks)
    sources = list(set([meta['source'] for meta in metadata_list]))
    
    # 3. Initialize the Groq LLM client
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    # Strictly enforce grounding via the system prompt
    system_prompt = (
        "You are 'The Unofficial Guide' AI assistant for George Mason University CS students.\n"
        "Your job is to answer user questions using ONLY the provided document context below.\n"
        "Strict Guardrails:\n"
        "1. If the context does not contain enough info to answer the question, reply exactly with: "
        "'I do not have sufficient information in the provided documents to answer this question.'\n"
        "2. Do NOT use outside knowledge or hallucinate truths.\n"
        "3. Keep your response direct, grounded, and concise.\n\n"
        f"CONTEXT FROM STUDENT DOCUMENTS:\n{context}"
    )
    
    # Send everything to Llama 3.3 70B on Groq
    completion = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        temperature=0.0 # 0.0 temperature prevents creative hallucinations
    )
    
    answer = completion.choices[0].message.content
    
    return {
        "answer": answer,
        "sources": sources
    }

if __name__ == "__main__":
    # Test your system locally right here in the terminal!
    test_query = "What is the policy or warning for CS 112?"
    print(f"🤔 Querying: '{test_query}'...\n")
    
    output = ask_unofficial_guide(test_query)
    
    print("🤖 ANSWER:")
    print(output["answer"])
    print("\n📚 RETRIEVED FROM SOURCE FILES:")
    for source in output["sources"]:
        print(f" - {source}")