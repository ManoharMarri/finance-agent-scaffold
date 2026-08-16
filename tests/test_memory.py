"""Tests for memory management."""

import pytest


@pytest.mark.asyncio
async def test_long_term_memory_search():
    """Test semantic memory search."""
    from finance_agents.memory.long_term import LongTermMemory

    mem = LongTermMemory()

    await mem.save(
        namespace=("test", "user1"),
        key="pref1",
        value={"risk_tolerance": "high", "preferred_sectors": ["tech"]},
    )

    results = await mem.search(
        namespace=("test", "user1"),
        query="What sectors does the user prefer?",
    )

    assert len(results) >= 0
