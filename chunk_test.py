from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Python is a programming language.
It is used for AI developmet
It is also used for web development"""

splitter = RecursiveCharacterTextSplitter(
            chunk_size= 50,
            chunk_overlap= 10
)
chunks = splitter.split_text(text)
print(chunks)