from openai import BadRequestError
from src.agent import build_agent

try:
    build_agent().invoke({"messages": [("user", "How many orders?")]})
except BadRequestError as e:
    print("Status:", e.status_code)
    print("Body:", e.body)