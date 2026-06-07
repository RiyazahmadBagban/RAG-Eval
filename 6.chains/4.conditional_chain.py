# from langchain_openai import ChatOpenAI
# from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

# model = ChatOpenAI()
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    task="conversational"
)

model1 = ChatHuggingFace(llm=llm)

# model2 = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash"
# )

parser = StrOutputParser()

# without class you might see output as positive,pos,neg,negative, this is positive review like outpu and with class you can actully control your llm output one word as in conditional chain we might need one word to compare and execute either of the chain

class Feedback(BaseModel):

    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model1 | parser2

# print(classifier_chain.invoke({'feedback': 'This is a beautiful phone'}))

# classifier_chain.get_graph().print_ascii()

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2 | model1 | parser),     
    (lambda x:x.sentiment == 'negative', prompt3 | model1 | parser),
    RunnableLambda(lambda x: "could not find sentiment")  
)   
 # RunnableLambda convert lambda function into runnabel whcih can work with chains
 # this is your x -->  sentiment='positive' i.e  x.sentiment =positive
# branch chain is in python if_elif_else 

chain = classifier_chain | branch_chain

print(chain.invoke({'feedback': 'This is a beautiful phone'}))

chain.get_graph().print_ascii()