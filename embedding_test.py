from langchain_huggingface import HuggingFaceEmbeddings

#create model
embeddings = HuggingFaceEmbeddings(
    model_name = "all-MiniLM-L6-v2"
)

text = "Python is for AI"

#convert txt
vector = embeddings.embed_query(text)

print(vector)
print(len(vector))
