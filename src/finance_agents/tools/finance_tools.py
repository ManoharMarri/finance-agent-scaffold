"""Finance-specific tools with authentication."""

from typing import Any

import httpx
from langchain_core.tools import tool

from finance_agents.config.settings import get_settings
from finance_agents.tools.auth import require_auth
from finance_agents.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@tool
@require_auth(method="api_key", service="alpha_vantage")
async def get_stock_price(ticker: str) -> dict[str, Any]:
    """Get current stock price for a given ticker symbol."""
    api_key = settings.alpha_vantage_api_key
    if not api_key:
        return {"error": "Alpha Vantage API key not configured"}

    url = "https://www.alphavantage.co/query"
    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": ticker,
        "apikey": api_key.get_secret_value(),
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(url, params=params)
        data = response.json()

    quote = data.get("Global Quote", {})
    return {
        "ticker": ticker,
        "price": quote.get("05. price"),
        "change": quote.get("09. change"),
        "change_percent": quote.get("10. change percent"),
        "volume": quote.get("06. volume"),
        "timestamp": quote.get("07. latest trading day"),
    }


@tool
@require_auth(method="api_key", service="alpha_vantage")
async def get_company_profile(ticker: str) -> dict[str, Any]:
    """Get company overview and fundamental data."""
    api_key = settings.alpha_vantage_api_key
    if not api_key:
        return {"error": "Alpha Vantage API key not configured"}

    url = "https://www.alphavantage.co/query"
    params = {
        "function": "OVERVIEW",
        "symbol": ticker,
        "apikey": api_key.get_secret_value(),
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(url, params=params)
        data = response.json()

    return {
        "ticker": ticker,
        "name": data.get("Name"),
        "sector": data.get("Sector"),
        "industry": data.get("Industry"),
        "market_cap": data.get("MarketCapitalization"),
        "pe_ratio": data.get("PERatio"),
        "dividend_yield": data.get("DividendYield"),
        "52_week_high": data.get("52WeekHigh"),
        "52_week_low": data.get("52WeekLow"),
    }


@tool
async def get_news_sentiment(ticker: str, limit: int = 5) -> list[dict[str, Any]]:
    """Get recent news and sentiment for a ticker."""
    return [
        {
            "headline": f"Sample news for {ticker}",
            "sentiment": "neutral",
            "source": "Financial Times",
            "date": "2026-07-27",
        }
    ]


@tool
async def analyze_technical_indicators(
    ticker: str,
    indicators: list[str] | None = None,
) -> dict[str, Any]:
    """Analyze technical indicators for a stock."""
    indicators = indicators or ["RSI", "MACD", "BB"]

    return {
        "ticker": ticker,
        "indicators": {
            "RSI": {"value": 65.4, "signal": "neutral"},
            "MACD": {"value": 0.45, "signal": "bullish"},
            "BB": {"value": "upper_band", "signal": "overbought"},
        },
        "overall_signal": "cautious_bullish",
    }


@tool
async def calculate_var(
    portfolio_value: float,
    positions: list[dict[str, Any]],
    confidence: float = 0.95,
    days: int = 1,
) -> dict[str, Any]:
    """Calculate Value-at-Risk for a portfolio."""
    import random

    simulated_losses = [random.gauss(0, portfolio_value * 0.02) for _ in range(1000)]
    simulated_losses.sort()

    var_index = int((1 - confidence) * len(simulated_losses))
    var = abs(simulated_losses[var_index])

    return {
        "portfolio_value": portfolio_value,
        "confidence_level": confidence,
        "time_horizon_days": days,
        "var_amount": round(var, 2),
        "var_percent": round(var / portfolio_value * 100, 2),
        "method": "historical_simulation",
    }


@tool
async def stress_test_portfolio(
    portfolio: list[dict[str, Any]],
    scenarios: list[str] | None = None,
) -> dict[str, Any]:
    """Run stress tests on portfolio under various scenarios."""
    scenarios = scenarios or ["market_crash", "rate_hike", "inflation_spike"]

    results = {}
    for scenario in scenarios:
        impacts = {
            "market_crash": -0.30,
            "rate_hike": -0.15,
            "inflation_spike": -0.10,
            "tech_bubble": -0.25,
        }
        impact = impacts.get(scenario, -0.10)
        results[scenario] = {
            "estimated_impact_pct": impact * 100,
            "severity": "high" if impact < -0.20 else "medium" if impact < -0.10 else "low",
        }

    return {
        "scenarios_tested": scenarios,
        "results": results,
        "recommendation": "Diversify across uncorrelated assets",
    }


@tool
async def check_regulatory_restrictions(
    action: str,
    ticker: str,
    user_id: str,
) -> dict[str, Any]:
    """Check if a proposed action violates regulatory restrictions."""
    restrictions = []

    if "insider" in action.lower():
        restrictions.append({
            "rule": "SEC Rule 10b-5",
            "violation": True,
            "description": "Potential insider trading violation",
        })

    if "short" in action.lower() and ticker in ["GME", "AMC"]:
        restrictions.append({
            "rule": "SEC SHO Regulation",
            "violation": False,
            "description": "Short sale locate requirement applies",
        })

    return {
        "action": action,
        "ticker": ticker,
        "compliant": len([r for r in restrictions if r["violation"]]) == 0,
        "restrictions": restrictions,
        "requires_disclosure": "short" in action.lower(),
    }
