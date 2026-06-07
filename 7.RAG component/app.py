# load library

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint,HuggingFaceEmbeddings,ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate


# indexing or load file

loader = PyPDFLoader(r'E:\Test\prtc2\7.RAG component\i-too-had-a-luv-story.pdf')
docs = loader.load()

# split docs into chunks

txt_split = RecursiveCharacterTextSplitter(chunk_size = 300, chunk_overlap = 100)
chunks = txt_split.split_documents(docs)

# coonect to api's
load_dotenv()

# create embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# llm = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen3-4B-Instruct-2507",
#     task="conversational"
# )

# model = ChatHuggingFace(llm=llm)

# create vector store
vector_store = FAISS.from_documents(chunks,embeddings)

# Retrieval

retriever = vector_store.as_retriever(search_type = 'similarity' ,search_keywargs = {'k':4} )
# txt = 'which type of feeling have discussed more in this paper'  # just to check

# retriever.invoke(txt) just to check

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template='''You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.
      {context}
      Question : {question} ''',

      input_variables = ["context","question"]
     
)
question = 'New recommendations for about romantic relationship, including emotional experiences, shared moments '
retrieved_docs    = retriever.invoke(question)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
final_prompt = prompt.invoke({"context": context_text, "question": question})

# Generation

answer = model.invoke(final_prompt)
print(answer.content)