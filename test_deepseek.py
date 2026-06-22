from ollama import chat

response = chat(
    model='deepseek-r1:7b',
    messages=[{'role': 'user', 'content': 'Hello!'}],
)
print(response.message.content)