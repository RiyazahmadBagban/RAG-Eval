
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

# you dont need api key in .env file to run this code

# os.environ['HF_HOME'] = 'D:/huggingface_cache'   ## if you are storing your cache file in d drive or e drive

# https://huggingface.co/models

# **`HuggingFacePipeline`** is used to run Hugging Face models **locally** inside LangChain using the Transformers pipeline.

# Here are its main uses:

# 1. It connects a Hugging Face `transformers.pipeline()` model to LangChain.
# 2. It allows you to run models offline without any API key.
# 3. It uses your local CPU or GPU for text generation.
# 4. It works with chat wrappers like `ChatHuggingFace`.
# 5. It is ideal when you want free, local, and customizable model execution.

# In short: **HuggingFacePipeline lets you use Hugging Face models locally with LangChain.**


llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    # model_id = "Qwen/Qwen3-4B-Instruct-2507",
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)
model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India")

print(result.content)