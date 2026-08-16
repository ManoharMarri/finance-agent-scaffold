# Finance Multi-Agent System

Production-ready multi-agent finance system built with LangGraph.

## Architecture

- **Supervisor**: Orchestrates agent routing and handoffs
- **Research Agent**: Market data, fundamental/technical analysis
- **Trading Agent**: Strategy evaluation and execution planning
- **Risk Agent**: VaR, stress testing, limit monitoring
- **Compliance Agent**: Regulatory checks and audit trails

## Features

- Short-term & Long-term memory (Postgres + Redis)
- Agent handoffs with `Command(goto=...)`
- Tool authentication with RBAC
- MCP integration (client + server)
- Structured logging
- Async I/O throughout

## Quick Start

```bash
# 1. Setup environment
cp .env.example .env
# Edit .env with your API keys

# 2. Start infrastructure
docker-compose up -d

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Run the application
python -m finance_agents.main

# 5. Run tests
pytest tests/ -v --cov=finance_agents
```

## Project Structure

```
finance_multi_agent/
├── src/finance_agents/
│   ├── config/          # Settings & agent configs
│   ├── core/            # Graph, state, supervisor
│   ├── agents/          # Domain-specific agents
│   ├── memory/          # Short & long term memory
│   ├── tools/           # Tool registry, auth, finance tools
│   ├── mcp/             # MCP client & server
│   ├── models/          # LLM factory
│   └── utils/           # Logging
└── tests/               # Test suite
```
