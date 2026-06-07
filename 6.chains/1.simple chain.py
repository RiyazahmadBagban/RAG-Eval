from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import   StrOutputParser
from dotenv import load_dotenv
load_dotenv()


prompt = PromptTemplate(
    template='generate 5 intersting point about {topic}'
    , input_variables=['topic']
)
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash"
# )

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic': 'china wall'})

# print(result)
chain.get_graph().print_ascii()
