from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
import streamlit as st


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

st.header('RT')

user_input= st.text_input('enter your prompt : ')

if st.button('summarize'):
    result = model.invoke(user_input)
    st.write(result.content)

# control c to stop terminal to come out of streamlit



