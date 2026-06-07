
from langchain.messages import SystemMessage,HumanMessage,AIMessage
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

message = [
    SystemMessage(content='You are helpfull assistant'),
    HumanMessage(content='Tell me about Lnagchain')
]
result = model.invoke(message)

message.append(AIMessage(content=result.content))
print(message)