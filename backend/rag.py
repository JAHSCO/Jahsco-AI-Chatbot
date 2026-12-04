from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# 1. Load PDF
loader = PyPDFLoader("documents/handbook.pdf")
documents = loader.load()

# 2. Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# 3. Split document into chunks
chunks = splitter.split_documents(documents)

# 4. Create embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# 5. Connect to ChromaDB
db = Chroma(
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)


# 6. Connect to Llama
llm = OllamaLLM(
    model="llama3.2:3b"
)

# Conversation memory
chat_history = ""

# Rewrite follow-up questions
def rewrite_question(question, chat_history):
    prompt = f"""
You are helping a document search system.

Based on the conversation history, rewrite the user's latest
question into a clear standalone question.

If the question is already clear, return it unchanged.

Do not answer the question.
Only return the rewritten question.

Conversation history:
{chat_history}

Latest question:
{question}

Standalone question:
"""

    rewritten_question = llm.invoke(prompt)

    return rewritten_question.strip()


# Main RAG function
def ask_question(question):

    global chat_history

    # 1. Rewrite question using conversation history
    search_query = rewrite_question(question, chat_history)

    # 2. Search ChromaDB
    results = db.similarity_search_with_score( search_query, k=3
    )

    # 3. Check relevance
    MAX_DISTANCE = 1.8

    if results[0][1] > MAX_DISTANCE:
        answer = "I couldn't find that information in the handbook."

        return {
            "answer": answer,
            "sources": []
        }

    # 4. Keep only relevant results
    results = [
        (doc, score)
        for doc, score in results
        if score <= MAX_DISTANCE
    ]

    # 5. Create context
    context = ""

    for doc, score in results:
        context += doc.page_content + "\n"

    # 6. Create prompt
    prompt = f"""
You are a helpful assistant.

Previous Conversation:
{chat_history}

Context:
{context}

Question:
{question}

Answer the user's question using ONLY the context provided below.

If the answer is not found in the context, say:
"I couldn't find that information in the handbook."

Do not make up information.

Answer:
"""

    # 7. Ask Llama
    answer = llm.invoke(prompt)

    # 8. Save conversation memory
    chat_history += f"""
User: {question}
AI: {answer}
"""
    # 9. Prepare sources
    sources = []

    for doc, score in results:
        sources.append({
            "source": doc.metadata["source"],
            "page": doc.metadata["page"] + 1
        })

    # 10. Return the answer and sources
    return {
        "answer": answer,
        "sources": sources
    }