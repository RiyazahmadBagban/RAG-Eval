
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_anthropic import ChatAnthropic

from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model = 'gemini-1.5-pro')
# model = ChatAnthropic(model='claude-sonnet-4-5-20250929')

model.invoke('what is capital of India')

# from langchain_openai import OpenAI
# from dotenv import load_dotenv

# load_dotenv()

# llm = OpenAI(model = 'gpt-3.5-turbo-instruct')  # paid LLM

# response = model.invoke("What is the capital of India?")
# print(response.content)

