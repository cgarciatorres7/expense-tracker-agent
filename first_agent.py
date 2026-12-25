from litellm import completion
from dotenv import load_dotenv
import os


load_dotenv()
ANTHROPIC_API_KEY = os.getenv('DATABASE_URL')

from litellm import completion

def query_lm(messages: list[dict[str, str]]) -> str:
    response = completion(
        model="anthropic/claude-sonnet-5",  # can be any provider + model
        messages=messages
    )
    return response.choices[0].message.content



if __name__ == "__main__":
    messages = [{"role": "user", "content": "Roll a d20"}]
    print(query_lm(messages))
