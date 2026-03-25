# Installation

## From PyPI

```bash
pip install verdict-engine
```

## Optional Extras

```bash
pip install verdict-engine[dashboard]   # Web dashboard (FastAPI + React)
pip install verdict-engine[mcp]         # MCP server integration
pip install verdict-engine[dev]         # Development tools
pip install verdict-engine[all]         # Everything
```

## From Source

```bash
git clone https://github.com/bingdongni/verdict.git
cd verdict
pip install -e ".[all]"
```

## Requirements

- Python 3.11 or later
- An LLM API key (OpenAI, Anthropic, Google, or any litellm-supported provider)

Set your API key as an environment variable:

```bash
export OPENAI_API_KEY="sk-..."
# or
export ANTHROPIC_API_KEY="sk-ant-..."
```
