from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

#1 Load PDF into sys

loader = PyPDFLoader("documents/handbook.pdf")
documents = loader.load()

#2 Create splitter  machine that split the document
splitter = RecursiveCharacterTextSplitter(
            chunk_size = 500,
            chunk_overlap = 100
)
#3 Split into chunks , break it into small pieces
chunks = splitter.split_documents(documents)

#creating embeing model, convert txt into numbers
embedding_model = HuggingFaceEmbeddings(
    model_name = "all-MiniLM-L6-v2"
)

#4 store in ChromaData basee
db = Chroma(
    embedding_function = embedding_model,
    persist_directory = "./chroma_db" 
)
  #llama model

llm = OllamaLLM(
model = "llama3.2:3b"
    )

def rewrite_question(question, chat_history):
    prompt = f"""
    You are helping a document search system.

    Based on the conversation history, rewrite the user's latest
    question into a clear standalone question.

    If the question is already clear, ruturn it unchanged.

    Do not answer the qeestion.
    Only return the rewriten question.

    Conversation history:
    {chat_history}

    Latest qudtion:
    {question}

    Standalone question:
    """    
    rewritten_question = llm.invoke(prompt)

    return rewritten_question.strip()

chat_history = ""

    #Question
while True:
    question = input("You: ")

    if question.lower() == "exit":
        break
    #retriv, relating queston to handbook

    #creating seaching query using conversation history
    search_query = rewrite_question(question, chat_history)
   
                    #retrive
    results = db.similarity_search_with_score(search_query, k=3)

    MAX_DISTANCE = 1.8
    if results[0][1] > MAX_DISTANCE:
        print("nAI: I couldnt find that information in the handbook.")
        continue
    results = [(doc, score)
            for doc, score in results
            if score <= MAX_DISTANCE]    

    print("\nRetrieved documents:")
    for doc, score in results:
        print("-------------------------------------")
        print(doc.page_content)
        print("Score:", score)

    #context creation
    context = ""
    for doc, score in results:
        context += doc.page_content + "\n"

    prompt = f"""
    You are a helpful assistent.

    Previous Conversation:
    {chat_history}

    context:
    {context}

    Question:
    {question}

    Answer the users question using ONLY using the context provided below.
    If the answer is not found in the context, say:
    "I couldn't find that information in the handbook."
    Do not make up information.

    Answer:
    """
    answer  = llm.invoke(prompt)
    chat_history += f"""
    user: {question}
    AI: {answer}
"""
    print("\nAI:", answer)

    print("\nSources:")
    for doc, score in results:
        print(
            f"- {doc.metadata['source']} "
            f"(Page {doc.metadata['page'] + 1})"
        )

