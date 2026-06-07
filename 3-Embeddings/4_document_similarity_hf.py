from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
# embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'tell me about bumrah'

doc_embeddings = embedding.embed_documents(documents)   # now the problem is we did not store this embeddig any where on server
# for this we creat vector store database so no need to generate again and again
query_embedding = embedding.embed_query(query)
# print(cosine_similarity([query_embedding], doc_embeddings))  # this gives you 2d list output
scores = cosine_similarity([query_embedding], doc_embeddings)[0]   # this gives you single list outoput

index, score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1] # after sorting to get highest score in descending order
# x:x[1] is based on similatity score not on index based and [-1] highest value first
print(query)
print(documents[index])
print("similarity score is:", score)






