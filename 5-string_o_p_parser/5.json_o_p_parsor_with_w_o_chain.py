from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id = "Qwen/Qwen3-4B-Instruct-2507",
    task="text-generation"
)

parser = JsonOutputParser()

model = ChatHuggingFace(llm=llm)

template = PromptTemplate(
    template='Give me age , name, and city  \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

#  # 1 method
# prompt = template.format()
# result = model.invoke(prompt)
# # print(result.content)
# final_result = parser.parse(result.content)
# print(final_result)

# or
 # 2 methoid
 
chain = template | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)

