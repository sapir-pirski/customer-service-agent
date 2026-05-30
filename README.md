# Bitext Customer Service Analyst Agent

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-ReAct%20workflow-1f6feb)
![FastMCP](https://img.shields.io/badge/FastMCP-3.3.1-2f80ed)
![Streamlit](https://img.shields.io/badge/Streamlit-chat%20UI-ff4b4b?logo=streamlit&logoColor=white)
![Memory](https://img.shields.io/badge/Memory-SQLite%20%2B%20profiles-2f9e44)
![Dataset](https://img.shields.io/badge/Dataset-Bitext%20Customer%20Service-f59f00)
![License](https://img.shields.io/badge/License-MIT-green)

![Project overview](docs/assets/readme-hero.svg)

A LangGraph-based ReAct data analyst agent for the
[Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
It answers grounded questions about customer support categories, intents,
examples, and response patterns while refusing unrelated questions.

The project includes a CLI, Streamlit chat UI, persistent conversation memory,
persistent user profile memory, query recommendations, deterministic evaluation
fixtures, and a FastMCP server exposing the dataset tools.

## Contents

- [What It Can Answer](#what-it-can-answer)
- [Demo](#demo)
- [Quickstart](#quickstart)
- [Run Modes](#run-modes)
- [Dataset](#dataset)
- [Model Choice](#model-choice)
- [Architecture](#architecture)
- [Tools](#tools)
- [Memory](#memory)
- [Query Recommendations](#query-recommendations)
- [MCP Server](#mcp-server)
- [Evaluation And Logging](#evaluation-and-logging)
- [Continuous Integration](#continuous-integration)
- [Project Structure](#project-structure)
- [References](#references)

## What It Can Answer

| Query type | Example | Behavior |
| --- | --- | --- |
| Structured | `How many refund requests did we get?` | Uses dataset filters and count tools. |
| Structured | `Show me 5 examples of the SHIPPING category.` | Returns grounded dataset examples. |
| Structured | `What is the distribution of intents in the ACCOUNT category?` | Computes category-level intent distribution. |
| Unstructured | `Summarize the FEEDBACK category.` | Uses grounded rows and summarizes patterns. |
| Unstructured | `How do agents respond to cancellation requests?` | Summarizes support response style from matching rows. |
| Mixed scope | `How many refunds are in the dataset and what is the capital of Russia?` | Answers the dataset part and refuses the unrelated part. |
| Out of scope | `Who won the 2024 Champions League?` | Politely refuses instead of using general knowledge. |

## Demo

The CLI prints the route, tool calls, observations, memory/recommender actions,
validation checks, and final answer.

### Terminal Recording

![Terminal demo recording](docs/assets/screenshots/terminal-demo.gif)

### CLI Run

![CLI run screenshot](docs/assets/screenshots/cli-run.png)

The screenshot above is based on a local smoke run:

```text
route: structured
answer: Dataset part - How many refund requests are in the dataset: There are 2992 rows matching category=REFUND.
Out-of-scope part: I cannot answer this because it is unrelated to the Bitext customer service dataset: what is the capital of Russia.
steps: Mixed-scope router -> Mixed-scope dataset sub-question -> Tool call requested -> Observation from filter_by_category -> Tool call requested -> Observation from count_rows -> Final answer -> Output grounding validation
```

### Streamlit App

![Streamlit app screenshot](docs/assets/screenshots/streamlit-app.png)

## Quickstart

Prerequisites:

- Python 3.10 or newer.
- A Nebius Token Factory API key.
- Dependencies from `requirements.txt`.

The repository includes `.python-version` with `3.13` as the preferred local
Python version. The setup script reads this file when selecting or installing a
Python interpreter.

Create the local environment file:

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder:

```text
NEBIUS_API_KEY=your_nebius_api_key_here
```

Run the full project setup and start the CLI:

```bash
bash run_full_project.sh --session my_session
```

The script:

- finds or installs a compatible Python version;
- prefers the version declared in `.python-version`;
- creates `.venv`;
- installs pinned dependencies;
- verifies that `NEBIUS_API_KEY` is configured;
- starts `main.py`.

Manual setup is also supported:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --session my_session
```

## Run Modes

### CLI

```bash
bash run_full_project.sh --session my_session
```

Use a stable user profile ID:

```bash
bash run_full_project.sh --session my_session --user user_123
```

If the venv is already active:

```bash
python main.py --session my_session --user user_123
```

### Streamlit UI

```bash
.venv/bin/streamlit run streamlit_app.py
```

The sidebar lets you switch `session_id` and `user_id`, so you can resume
conversation checkpoints and user profile memory.

### MCP Server

Use an MCP client to connect to the server. The server uses `stdio`, so running
`python mcp_server.py` directly starts the server process but is not an
interactive chat shell.

```bash
.venv/bin/python mcp_server.py
```

See [MCP Server](#mcp-server) for a client example.

### Tests And Evaluation

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python scripts/evaluate_agent.py --runs 1
```

End-to-end agent evaluation can call the configured Nebius model:

```bash
.venv/bin/python scripts/evaluate_agent.py --runs 3 --include-agent
```

### Makefile Shortcuts

Common local commands are wrapped in `Makefile` targets:

```bash
make setup SESSION=my_session
make cli SESSION=my_session
make streamlit
make mcp
make test
make eval
make ci
```

`make ci` mirrors the deterministic GitHub Actions checks and does not run
Nebius-backed end-to-end evaluation.

## Dataset

The dataset is loaded with `datasets.load_dataset` from Hugging Face:

<https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset>

It contains synthetic customer service requests with categories, intents, and
agent responses. This project uses it as an analysis source, not as fine-tuning
data.

Runtime dataset cache is stored under `data/cache/` and is ignored by Git.

## Model Choice

Default generation model:

```text
meta-llama/Llama-3.3-70B-Instruct
```

Default router model:

```text
meta-llama/Llama-3.3-70B-Instruct
```

Both values are Nebius Token Factory model names. The same model is used for
`NEBIUS_MODEL` and `ROUTER_MODEL` to keep behavior consistent and avoid routing
mistakes from a weaker model.

The prompt is selected by model name in `src/prompts.py`. For
`meta-llama/Llama-3.3-70B-Instruct`, the system message follows Llama 3.x style
role content: date header, role, scope, tool-use policy, and answer policy.
LangChain sends it as a `SystemMessage` through Nebius' OpenAI-compatible chat
API, so raw Llama chat-template tokens are not manually inserted.

## Architecture

![Architecture diagram](docs/assets/architecture.svg)

Main workflow:

1. User input enters from CLI or Streamlit.
2. Input guardrail blocks prompt injection and likely secret leakage.
3. Mixed-scope router splits compound inputs and refuses unrelated parts.
4. Router classifies the dataset query as structured, unstructured, or out of scope.
5. Deterministic branches resolve follow-ups, recommendations, and compound counts.
6. ReAct loop selects dataset tools when runtime tool choice is useful.
7. Tools return structured observations with `error` and `next_step_hint` fields.
8. Grounding validation checks dataset answers against tool observations.
9. Memory persists conversation checkpoints and distilled user profile facts.
10. Final response returns the answer plus reasoning steps.

The ReAct loop is capped with `MAX_AGENT_ITERATIONS`, clamped to the assignment
range of 10 to 15. If the loop reaches the limit, the agent returns a graceful
fallback instead of spinning forever.

## Tools

All dataset tools have clear descriptions and Pydantic input schemas in
`src/schemas.py`.

| Tool | Purpose |
| --- | --- |
| `list_categories` | List dataset categories, optionally with counts. |
| `list_intents` | List intents, optionally filtered by category. |
| `filter_by_category` | Filter rows by category. |
| `filter_by_intent` | Filter rows by intent. |
| `count_rows` | Count rows in a filtered or unfiltered view. |
| `show_examples` | Return representative customer/agent examples. |
| `search_rows` | Search rows by exact phrase or inferred filter, with lexical fallback. |
| `lexical_search_rows` | BM25-style lexical search with row IDs, scores, and matched terms. |
| `intent_distribution` | Return intent counts and percentages. |
| `summarize_subset` | Return grounded rows and statistics for summarization. |

Example multi-step reasoning:

```text
Question: How many refund requests did we get?
Plan: filter_by_intent("get_refund") -> count_rows()
```

## Memory

Conversation memory:

- implemented with LangGraph checkpoints;
- persisted in SQLite at `storage/checkpoints/langgraph.sqlite`;
- keyed by the CLI `--session` argument.

User profile memory:

- stored separately under `storage/profiles/`;
- keyed by `--user`, or by `--session` if `--user` is omitted;
- stores distilled facts such as name, preferences, and frequently discussed
  topics, not raw chat history.

Supported follow-ups:

```text
Show me 3 examples from the REFUND category
Show me 3 more
How many complaints did we get?
What about refunds?
What is the total count of the last two?
```

Supported profile question:

```text
What do you remember about me?
```

## Query Recommendations

Ask:

```text
What should I query next?
```

The agent inspects conversation memory and user profile facts, suggests one
relevant next dataset query, and waits for confirmation before executing it.

Example:

```text
User: What should I query next?
Agent: Based on your interest in refund data, I suggest:
What is the distribution of intents in the REFUND category? Should I go ahead?
User: I'd rather see examples instead.
Agent: Then I suggest: Show 5 examples from the REFUND category. Should I go ahead?
User: Yes, do it.
Agent: Runs the tools and returns examples with reasoning steps.
```

## MCP Server

The FastMCP server exposes dataset tools for external clients:

- `list_categories`
- `list_intents`
- `count_rows`
- `show_examples`
- `search_rows`
- `lexical_search_rows`
- `intent_distribution`
- `summarize_subset`

Start the server manually:

```bash
.venv/bin/python mcp_server.py
```

For local development, it is easier to let a client start the stdio server:

```bash
.venv/bin/python - <<'PY'
import asyncio
from fastmcp import Client


async def main() -> None:
    async with Client("mcp_server.py") as client:
        result = await client.call_tool(
            "list_categories", {"include_counts": False}
        )
        print(result.data)


if __name__ == "__main__":
    asyncio.run(main())
PY
```

Expected result shape:

```text
{
  "error": None,
  "total_rows": ...,
  "total_categories": ...,
  "categories": [...]
}
```

## Evaluation And Logging

Reasoning output appears in the CLI and Streamlit UI. Each `agent.invoke()`
also appends a structured JSONL trace at `TRACE_LOG_PATH`.

Trace records include:

- route;
- answer;
- reasoning steps;
- latency;
- step count;
- tool-call count;
- observation count;
- validation count;
- retrieval diagnostics;
- row-level evidence IDs when retrieval tools are used.

Run deterministic tests:

```bash
.venv/bin/python -m unittest discover -v
```

Run the local evaluation gate:

```bash
.venv/bin/python scripts/evaluate_agent.py --runs 3
```

The evaluation report includes pass rate, router accuracy, guardrail pass rate,
p50/p95 latency, context precision, per-slice metrics, bootstrap confidence
intervals, failure buckets, and a final `ship` / `do-not-ship` style decision.

Compare against a previous report:

```bash
.venv/bin/python scripts/evaluate_agent.py --baseline-report artifacts/eval/latest_report.json
```

### Optional Visual Debugging

The project already prints reasoning steps in the CLI and Streamlit UI and
writes local JSONL traces. For deeper debugging, you can optionally use
LangGraph Studio or LangSmith to inspect graph execution, node transitions,
tool calls, observations, and memory/checkpoint behavior.

This is optional and not required to run the assignment. No LangSmith API key is
required for the default local workflow.

## Continuous Integration

The repository includes a GitHub Actions workflow at
`.github/workflows/ci.yml`.

CI runs only deterministic checks:

- dependency installation from `requirements.txt`;
- Python syntax compilation for `src/`, `scripts/`, and `tests/`;
- `run_full_project.sh` bash syntax validation;
- unit tests with `python -m unittest discover -v`;
- deterministic evaluation with `python scripts/evaluate_agent.py --runs 1`;
- upload of generated evaluation JSON reports as workflow artifacts.

The workflow intentionally does not run `--include-agent`, so it does not need
`NEBIUS_API_KEY` and does not spend model credits. End-to-end Nebius-backed
evaluation should be run manually or in a separate protected workflow with the
API key stored as a repository secret.

## Production Improvements

The following improvements were applied according to the fifth lecture of the
**From AI model to AI production** course module:

- deterministic workflow branches before agentic autonomy;
- prompt-injection and secret-leakage guardrails;
- predictable tool error contracts;
- `next_step_hint` recovery guidance from tools;
- lexical retrieval fallback for vague natural-language queries;
- row-level evidence IDs;
- retrieval diagnostics with scores, matched terms, and inferred filters;
- compound query decomposition;
- mixed-scope query splitting and partial refusal;
- output grounding validation;
- summary self-checks;
- structured JSONL trace logging;
- deterministic evaluation fixtures and EDD gates;
- per-slice reporting, confidence intervals, and failure bucketization.

The project is not a full RAG system: it does not build embeddings or a vector
database. It applies retrieval-style grounding over dataset rows with structured
filters and lexical search.

## Project Structure

```text
.
├── main.py                    # CLI entry point
├── mcp_server.py              # FastMCP server entry point
├── streamlit_app.py           # Streamlit chat UI
├── run_full_project.sh        # venv + dependency setup + CLI launcher
├── Makefile                   # local command shortcuts
├── requirements.txt           # pinned dependencies
├── .python-version            # preferred local Python version
├── LICENSE                    # MIT license
├── SECURITY.md                # secret-handling and reporting policy
├── TASK.md                    # assignment brief
├── docs/assets/               # README visuals
├── .github/workflows/ci.yml   # deterministic CI checks
├── scripts/evaluate_agent.py  # local evaluation runner
├── src/
│   ├── agent.py               # LangGraph workflow
│   ├── cli.py                 # interactive CLI loop
│   ├── config.py              # env/model settings
│   ├── data_loader.py         # Hugging Face dataset loader
│   ├── guardrails.py          # input and output safety checks
│   ├── memory.py              # SQLite checkpoint persistence
│   ├── profile.py             # user profile memory
│   ├── prompts.py             # model-specific prompts
│   ├── recommender.py         # query recommender flow
│   ├── router.py              # query routing and mixed-scope splitting
│   ├── schemas.py             # Pydantic schemas
│   ├── tools.py               # dataset tools
│   └── tracing.py             # JSONL run traces
└── tests/                     # unit tests and golden eval cases
```

Ignored runtime files:

- `.env`
- `.venv/`
- `data/cache/`
- `storage/checkpoints/*.sqlite`
- `storage/profiles/*.json`
- `storage/traces/*.jsonl`
- `artifacts/eval/*.json`

## Submission Notes

- Keep `.env.example`; do not commit `.env`.
- Keep `.gitkeep` files in empty runtime directories.
- The repository should include `requirements.txt`, `README.md`, `TASK.md`,
  source code, tests, scripts, and README assets.
- The assignment asks for the first and last names of both students in the
  repository name before submission.

## References

Documentation style and structure were checked against current README guidance
and popular project examples:

- [GitHub Docs: About README files](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)
- [GitLab Docs: GitLab Flavored Markdown](https://docs.gitlab.com/user/markdown/)
- [GitLab Docs: Badges](https://docs.gitlab.com/user/project/badges/)
- [LangGraph repository README](https://github.com/langchain-ai/langgraph)
- [FastMCP repository README](https://github.com/PrefectHQ/fastmcp)
- [FastMCP client commands](https://gofastmcp.com/cli/client)
