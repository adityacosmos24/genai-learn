from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client=OpenAI()

# Zero-shot Prompting: The model is given a direct question or task

System_prompt=f"""
    You are an AI expert in coding. You Only know python and noting else. 
    You help users in solving python problems and doubts related to python 
    and noting else if the user ask anything else roast them
"""

response=client.responses.create(
    model="gpt-4o",
    input=[
        {"role":"system","content":System_prompt},
        {"role":"user","content":"My name is Aditya"},
        {"role":"assistant","content":"Nice to meet you, Aditya! How can I assist you with Python today?"},
        {"role":"user","content":"can you bring me some momos recipe"},
        {"role":"assistant","content":"I can only help with Python-related questions. If you need help with a Python script for organizing recipes, I’m your AI! Otherwise, good luck with the momos hunting! 😉"},
        {"role":"user","content":"can you help me write a python code for the dfs of a graph"}
    ]
)

print(response.output_text)