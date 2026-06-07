
# # from langchain_openai import OpenAI
# from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# from dotenv import load_dotenv

# load_dotenv()

# # the big difference
# # you use only huggingfaceendpoint for "llm model"
# # along with huggingfaceendpoint you have to use chathuggingface for "chat model "


# # befor runnig edit permission in api key to read 
# llm = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen3-4B-Instruct-2507",
#     task="conversational"
# )

# model = ChatHuggingFace(llm=llm)

# response = model.invoke("What is the capital of India?")
# print(response.content)

# # llm = OpenAI(model = 'gpt-3.5-turbo-instruct')  # paid LLM

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)


result = llm.invoke(
    "what is capital of India?"
)

print(result.content)
