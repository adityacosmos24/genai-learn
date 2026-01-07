from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

text = "dog chases cat"

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=text
)

print(response.data)
print("vector embeddings:", response.data[0].embedding)
print("embedding length:", len(response.data[0].embedding))