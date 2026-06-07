
# befor this 3.a file execut in terminal using "pythom file name"

# Static Prompt
# A static prompt is fixed and does not change.
# It is the same every time you send it to the model.
# Example:
# "Translate this sentence into Hindi."
# this gives more control to user

# Dynamic Prompt
# A dynamic prompt changes based on user input or data.
# It uses variables to generate different prompts each time.
# Example:
# "Translate this sentence into Hindi: {user_input}"




# working code  with single message static prompt input 
# static prompt example

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import load_prompt

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

st.header('Reasearch Tool')

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

   # validate_template if you give more thean expected or less place holde then error pop up

template = load_prompt('template.json')

# place holder filled
prompt = template.invoke(
    {
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    }
      
)
if st.button('summary') :
    result = model.invoke(prompt)
    st.write(result.content)
