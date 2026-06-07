from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()
# you use only huggingfaceendpoint
# llm = HuggingFaceEndpoint(
#     repo_id="TinyLlama/TinyLlama-1.1B-Chat-v0.2",
#     task="text-generation"
# )

# response = llm.invoke("What is the capital of China?")

# print(response)  # hallucination


from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v0.2",
    task="text-generation",
    max_new_tokens=50,
    temperature=0.1
)

prompt = """
Answer the following question in one sentence.

Question: What is the capital of China?
Answer:
"""

response = llm.invoke(prompt)  # accurate

print(response)

