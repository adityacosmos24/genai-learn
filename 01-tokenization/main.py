import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o")
text = "hello my name is aditya"

tokens = encoding.encode(text)
print(tokens)
result = encoding.decode(tokens)

print(text == result)
