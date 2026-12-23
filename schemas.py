"""The structured output of the agent: a validated company report.

Every `description=` below ends up in the JSON Schema sent to the LLM,
so these descriptions are instructions for the model, not just documentation.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator


class Identity(BaseModel):
    # name may be None: for an unknown query, a required name would force the model to invent one.
    name: str | None = Field(description="Official company name, e.g. 'Apple Inc.', or null if no company was found")
    ticker: str = Field(
        description="Ticker found by get_company_info, e.g. 'AAPL' or 'D05.SI'. "
        "If no company was found, repeat the user's query exactly as given"
    )
    sector: str | None = Field(description="Business sector, or null if unknown")
    country: str | None = Field(description="Country of headquarters, or null if unknown")
    currency: str | None = Field(description="Currency of the stock price and market cap, e.g. 'USD'")
    market_cap: float | None = Field(ge=0, description="Market capitalisation in `currency`, or null if unknown")


class PriceMove(BaseModel):
    last_close: float | None = Field(gt=0, description="Most recent closing price, or null if unknown")
    return_1m_pct: float | None = Field(description="Price change over the last month, in percent (e.g. -3.2)")
    return_6m_pct: float | None = Field(description="Price change over the last six months, in percent")


class NewsFact(BaseModel):
    fact: str = Field(description="One recent, notable fact about the company, in one sentence")
    source_title: str = Field(description="Title of the article the fact comes from")
    source_url: HttpUrl = Field(description="URL of that article")
    published: date | None = Field(default=None, description="Publication date of the article, if known")


class Sentiment(BaseModel):
    # None means "no relevant news", which is different from 0 ("neutral news").
    score: float | None = Field(
        ge=-1, le=1,
        description="Overall news sentiment, from -1 (very negative) to 1 (very positive). "
        "Use null if there is no relevant news: 0 means neutral, not unknown",
    )
    justification: str = Field(description="One or two sentences explaining the score")


class CompanyReport(BaseModel):
    identity: Identity
    price: PriceMove
    # No minimum: forcing 3 facts would push the model to invent some when news is scarce.
    key_facts: list[NewsFact] = Field(
        max_length=5,
        description="Aim for 3 to 5 recent notable facts about this company, each with its source. "
        "Never invent one: give fewer (even zero) if there is not enough relevant news",
    )
    sentiment: Sentiment
    # No minimum: for an unknown company, a required risk would have to be invented.
    risks: list[str] = Field(
        description="Main risks for the company, one short sentence each. Empty list if no company was found"
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="How reliable this report is. Use 'low' if data was missing or news was scarce"
    )
    confidence_reason: str = Field(description="Why this confidence level was chosen")
    sources: list[HttpUrl] = Field(description="Every URL used to build this report")

    # A custom rule that checks several fields together: runs after field validation.
    @model_validator(mode="after")
    def facts_must_cite_listed_sources(self) -> "CompanyReport":
        listed = {str(url) for url in self.sources}
        missing = [str(f.source_url) for f in self.key_facts if str(f.source_url) not in listed]
        if missing:
            raise ValueError(f"These fact URLs are not in `sources`: {missing}")
        return self
