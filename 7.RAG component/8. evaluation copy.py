
from langchain_huggingface import HuggingFaceEmbeddings,ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()
# import os
# os.environ['HUGGINGFACEHUB_API_TOKEN'] =os.getenv('HUGGINGFACEHUB_API_TOKEN')

# Install Dependencies
# !pip install -q langchain
# !pip install -q ragas
# !pip install -q faiss-cpu
# !pip install -q langchain-openai
# !pip install -q tiktoken

# Cell [7] - Imports


# Cell [8] - Load the Data
loader = PyPDFLoader(r"E:\Test\prtc2\7.RAG component\full-transcript-of--president-trump-sotu_2026.pdf")
document = loader.load()

# Cell [9] - Chunking the Data
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(document)

# Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Cell (FAISS Vector Store)
vectordb = FAISS.from_documents(chunks, embeddings)

# Cell [13] - Retriever
retriever = vectordb.as_retriever()

# Cell [14] - Defining LLM
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

# Define Prompt Template
template = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use two sentences maximum and keep the answer concise.
Question: {question}
Context: {context}
Answer:"""



# Cell [17] - Create Prompt
prompt = ChatPromptTemplate.from_template(template)

## Setting UP RAG Pipeline
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)


# Cell [19] - Test the chain
# chain.invoke("What did president say about Justic Breyer?")

# Cell [20] - Questions list
questions = ["What did the President say about Justic Breyer?",
             "What did the President say abou Intel's CEO?",
             "What did the President say about gun violence?"]

# Cell [21] - Ground truths
ground_truths = ["The president said that Justice Breyer has dedicated his life to serve the country and thanked him for his service.",
                 "The president said that Pat Gelsinger is ready to increase Intel's investment to $100 billion.",
                 "The president asked Congress to pass proven measures to reduce gun violence."]

# Cell [25] - Initialize lists
answer = []
content = []

# Cell [26] - Inference
for query in questions:
    answer.append(chain.invoke(query))
    # content.append([docs.page_content for docs in retriever.get_relevant_documents(query)])
    content.append([doc.page_content for doc in retriever.invoke(query)])

# Cell [30] - To dict
data = {
    "question": questions,
    "ground_truth": ground_truths,
    "answer": answer,
    "contexts": content
}

# Cell [31] - Create Dataset 
from datasets import Dataset
dataset = Dataset.from_dict(data)

# dataset

# RAGAS Evaluation
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)

result = evaluate(dataset=dataset,
                  metrics=[
                      context_precision,
                      context_recall,
                      faithfulness,
                      answer_relevancy],
                  llm=model,
                  embeddings=embeddings
                  )

# result.to_pandas()
print(result)