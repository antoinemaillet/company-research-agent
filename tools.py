"""The agent's tools: plain Python functions that fetch real data from Yahoo Finance.

Pydantic AI sends each function's name, typed parameters and docstring to the LLM.
The docstring is therefore part of the prompt: it tells the model when to use the tool.
"""

import yfinance as yf

from cache import load_from_cache, save_to_cache


def get_company_info(query: str) -> dict:
    """Find a listed company from its name or ticker, and get its profile.

    Call this first: it returns the exact Yahoo Finance ticker to use with the other tools,
    plus name, sector, country, currency and market capitalisation.

    Args:
        query: Company name or ticker, e.g. 'Apple', 'AAPL', 'DBS' or 'LVMH'.
    """
    print(f"[tool] get_company_info(query={query!r})")

    cache_key = f"info_{query}"
    cached = load_from_cache(cache_key)
    if cached is not None:
        print("       -> from cache")
        return cached
    print("       -> calling Yahoo Finance")

    # 1. Name or ticker -> ticker. Keep stocks only (Yahoo also returns futures, ETFs...).
    search = yf.Search(query, max_results=8, news_count=0)
    stocks = [q for q in search.quotes if q.get("quoteType") == "EQUITY"]
    if not stocks:
        return {"error": f"No listed company found for {query!r}."}
    ticker = stocks[0]["symbol"]  # best match first, usually the main listing

    # 2. Profile of that ticker.
    info = yf.Ticker(ticker).info
    result = {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "country": info.get("country"),
        "currency": info.get("currency"),
        "market_cap": info.get("marketCap"),
        "exchange": stocks[0].get("exchange"),
        # Other matches, so the model can see when the query was ambiguous.
        "other_candidates": [q["symbol"] for q in stocks[1:4]],
    }
    save_to_cache(cache_key, result)
    return result


def get_recent_news(ticker: str) -> dict:
    """Get recent news articles about a stock: title, date, publisher, summary and URL.

    Use these articles, and only these, for key facts, sentiment and sources.
    Some articles only mention the company in passing: ignore those that are not really about it.

    Args:
        ticker: Yahoo Finance ticker symbol, as returned by get_company_info.
    """
    print(f"[tool] get_recent_news(ticker={ticker!r})")

    cache_key = f"news_{ticker}"
    cached = load_from_cache(cache_key)
    if cached is not None:
        print("       -> from cache")
        return cached
    print("       -> calling Yahoo Finance")

    articles = []
    for item in yf.Ticker(ticker).news:
        content = item.get("content", {})
        # Prefer the original article URL; fall back to the Yahoo page.
        url = (content.get("canonicalUrl") or {}).get("url") \
            or (content.get("clickThroughUrl") or {}).get("url")
        if not content.get("title") or not url:
            continue  # unusable without a title and a source
        articles.append({
            "title": content["title"],
            "date": (content.get("pubDate") or "")[:10],  # keep 'YYYY-MM-DD'
            "publisher": (content.get("provider") or {}).get("displayName"),
            "summary": (content.get("summary") or "")[:400],  # cut long summaries to save tokens
            "url": url,
        })

    if not articles:
        return {"error": f"No recent news found for {ticker!r}."}
    result = {"ticker": ticker, "articles": articles}
    save_to_cache(cache_key, result)
    return result


def get_price_history(ticker: str) -> dict:
    """Get the latest closing price and the 1-month and 6-month price changes of a stock.

    Always use this tool for any price or return figure: never guess prices.

    Args:
        ticker: Yahoo Finance ticker symbol, as returned by get_company_info (e.g. 'AAPL' or 'D05.SI').
    """
    print(f"[tool] get_price_history(ticker={ticker!r})")  # visible log of each call

    # 1. Already fetched recently? Then answer from the cache, without calling Yahoo.
    cache_key = f"price_{ticker}"
    cached = load_from_cache(cache_key)
    if cached is not None:
        print("       -> from cache")
        return cached

    # 2. Otherwise, ask Yahoo Finance.
    print("       -> calling Yahoo Finance")
    prices = yf.Ticker(ticker).history(period="6mo")
    if prices.empty:
        # Tell the model clearly, instead of crashing: it can then try another ticker.
        return {"error": f"No price data found for ticker {ticker!r}."}

    close = prices["Close"]
    last = float(close.iloc[-1])  # float(): plain Python number instead of numpy.float64
    # Returns are computed here in Python, never by the LLM.
    result = {
        "ticker": ticker,
        "as_of": str(close.index[-1].date()),
        "last_close": round(last, 2),
        "return_1m_pct": round(100 * (last / float(close.iloc[-22]) - 1), 2),  # ~21 trading days per month
        "return_6m_pct": round(100 * (last / float(close.iloc[0]) - 1), 2),
    }

    # 3. Save it for next time. (Errors above are returned early and never cached.)
    save_to_cache(cache_key, result)
    return result
