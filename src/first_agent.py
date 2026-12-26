from litellm import completion
from dotenv import load_dotenv
import os

# this is a manual file for learning, do not modify.
# Check the other agent file for reference


load_dotenv()
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')

def query_lm(messages: list[dict[str, str]]) -> str:
    response = completion(
        model="anthropic/claude-sonnet-5",  # can be any provider + model
        messages=messages
    )
    return response.choices[0].message.content



if __name__ == "__main__":
    messages = [{"role": "user", "content": "Roll a d20"}]
    print(query_lm(messages))
