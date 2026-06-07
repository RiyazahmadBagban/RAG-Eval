# this chatbot is not deploying in streamlit but in consol only 
# you can see message as system msg, user msg and ai msg


from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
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


chat_history = []
while True:
    user_io = input('You as user: ')
    chat_history.append(user_io)
    if user_io == 'exit':
        break

    result = model.invoke(user_io)
    chat_history.append(result)
    print('AI ', result.content) 

print(chat_history)

