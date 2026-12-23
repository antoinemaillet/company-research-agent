"""The company research agent, defined once and reused by main.py and the evaluation."""

from pydantic_ai import Agent

import config  # loads GOOGLE_API_KEY from .env and holds the model name
from retry import run_with_retry
from schemas import CompanyReport
from tools import get_company_info, get_price_history, get_recent_news

INSTRUCTIONS = """\
You are a financial research assistant.
Fill in the company report for the company the user asks about.
Use the tools to get real data. Never invent a number, a fact or a URL:
every number must come from a tool, every key fact from a news article returned by get_recent_news.
If you do not know a value, use null (or an empty list), and lower the confidence level accordingly.
"""

agent = Agent(
    config.MODEL,
    output_type=CompanyReport,
    instructions=INSTRUCTIONS,
    tools=[get_company_info, get_price_history, get_recent_news],
    retries=2,
)


def research(query: str):
    """Run the agent on a company name or ticker. Returns the full run result.

    result.output is the validated CompanyReport; result.all_messages() and
    result.usage hold the exchanges and their cost.
    """
    return run_with_retry(agent, f"Research this company: {query}")
