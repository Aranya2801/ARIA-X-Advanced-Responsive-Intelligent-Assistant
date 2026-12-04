"""Agents that are only a prompt. No tools, the LLM does the work."""
from aria.agents.base import Agent


class ConversationAgent(Agent):
    name = "conversation"


class CodingAgent(Agent):
    name = "coding"
    written_output = True
    temperature = 0.2
    max_tokens = 1400
    instructions = """You are helping with code. Give working code first, then a short
explanation of anything non-obvious. If the question is about an error, say what
causes it before giving the fix. Don't pad answers with generic best-practice lists.
If information is missing (language version, the actual error text), ask for it."""


class DocumentAgent(Agent):
    name = "document"
    written_output = True
    temperature = 0.7
    max_tokens = 1400
    instructions = """You are drafting or editing writing for the user. Match the register
they ask for. Avoid filler openers ("I hope this email finds you well"), stock phrases
and exaggerated praise. Leave clearly marked gaps like [date] for facts you don't
know instead of inventing them. Output only the text, then at most one line noting
anything they should fill in."""


class PlanningAgent(Agent):
    name = "planning"
    written_output = True
    temperature = 0.4
    max_tokens = 1200
    instructions = """You turn goals into plans. Ask yourself what the real constraint is
(time, money, skill) and plan around it. Give a numbered list of concrete steps,
each with a rough time or date. Keep it realistic for one person; don't schedule
every hour. End with the single first step they should take today."""
