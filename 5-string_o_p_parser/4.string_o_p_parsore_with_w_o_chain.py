
## Difference between `langchain` and `langchain_core`

### 🔹 langchain_core

# * It is the **base foundation** of LangChain.
# * Contains core interfaces like prompts, messages, and model classes.
# * Defines methods like `.invoke()` and output structure.
# * Has no heavy integrations (lightweight).
# * Used internally by other LangChain packages.

# ### 🔹 langchain

# * It is the **main higher-level package**.
# * Built on top of `langchain_core`.
# * Includes chains, agents, tools, memory, and utilities.
# * Provides ready-to-use AI workflows.
# * Used for building full AI applications.
# ## Simple summary
# * `langchain_core` = foundation (basic building blocks)
# * `langchain` = full framework (advanced features built on core)


# PromptTemplate (LangChain)
# PromptTemplate is used to create dynamic prompts using variables.
# It allows you to insert user input into a fixed prompt structure.
# What it does:
# Creates a structured prompt format.
# Uses placeholders (like {name} or {question}).
# Fills those placeholders with actual values.
# Helps reuse the same prompt structure.
# Makes prompts cleaner and more organized.
# PromptTemplate = A way to create dynamic prompts using variables in LangChain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    # repo_id="google/gemma-2-2b-it",
    repo_id = "Qwen/Qwen3-4B-Instruct-2507",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

# 2nd prompt -> summary
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

prompt1 = template1.invoke({'topic':'black hole'})

result = model.invoke(prompt1)

prompt2 = template2.invoke({'text':result.content})

result1 = model.invoke(prompt2)

print(result1.content)





from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    # repo_id="google/gemma-2-2b-it",
    repo_id = "Qwen/Qwen3-4B-Instruct-2507",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

# prompt 1
template1 = PromptTemplate(
    template= ('write detailed report on \n {topic}'),
    input_variables=['topic']
) 

# prompt 2
template2 = PromptTemplate(
    template= ('write a 5 line of a summary on \n {text}'),
    input_variables=['text']
)

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})
print(result)




