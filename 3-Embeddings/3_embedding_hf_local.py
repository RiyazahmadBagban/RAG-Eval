

# https://huggingface.co/models?library=sentence-transformers&sort=trending

# it get download into system
# sentence-transformers/all-MiniLM-L6-v2 is an embedding model from Hugging Face that converts text into numerical vectors.
# Here is what it does:
# It takes a sentence or paragraph as input.
# It converts the text into a fixed-size vector (384-dimensional).
# Similar sentences produce similar vectors.
# It is optimized for semantic similarity tasks.
# It is lightweight and fast, so it runs well on CPU.

from langchain_huggingface import HuggingFaceEmbeddings
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

vector = embedding.embed_documents(documents)

print(str(vector))