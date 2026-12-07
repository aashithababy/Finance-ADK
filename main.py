"""
Simple CLI runner for the AI Stock Analyst ADK agent.

Usage:
    python main.py "Analyse INFY for the last year."
    python main.py            # interactive loop

Requires a GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.
Get a free key at https://aistudio.google.com/apikey and put it in a
.env file (see .env.example) or export it in your shell.
"""

import asyncio
import sys

from dotenv import load_dotenv
from google.adk.runners import InMemoryRunner
from google.genai import types

from stock_analyst_agent.agent import root_agent

load_dotenv()

APP_NAME = "ai_stock_analyst"
USER_ID = "local_user"


async def ask(runner: InMemoryRunner, session_id: str, question: str) -> str:
    message = types.Content(role="user", parts=[types.Part(text=question)])
    final_text = ""
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=message
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)
    return final_text


async def main() -> None:
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID
    )

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"\n> {question}\n")
        answer = await ask(runner, session.id, question)
        print(answer)
        return

    print("AI Stock Analyst (type 'exit' to quit)")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer = await ask(runner, session.id, question)
        print(f"\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())
