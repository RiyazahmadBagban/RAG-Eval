# this chatbot is not deploying in streamlit but in consol only 
# you can see message as system msg, user msg and ai msg


from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain.messages import SystemMessage,AIMessage,HumanMessage
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

# while True:
#     user_io = input('You as user: ')
#     if user_io == 'exit':
#         break
#     result = model.invoke(user_io)
#     print('AI ', result.content) 


chat_history = [
    SystemMessage('you are and helpfull assistant :')
    ]
while True:
    user_i_p = input('You as user: ')
    chat_history.append(HumanMessage(content=user_i_p))
    if user_i_p == 'exit':
        break

    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print('AI ', result.content) 

print(chat_history)

