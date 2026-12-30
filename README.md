# LiqFlow MCP server

Source of the hosted MCP server at **`https://liqflow.app/mcp`**: Hyperliquid
liquidation levels, whale positions, stop orders, liquidation fills, trader
cohorts, cross-exchange funding, charts and email alerts, as 38 tools an AI
assistant can call. The data is read from [LiqFlow](https://liqflow.app)'s own
Hyperliquid node.

**It needs a LiqFlow API key**, the same key as the LiqFlow API. Free keys
(25,000 calls a month) are at <https://liqflow.app/developers>; tool calls
count against the key's plan like any API call. Without a key you can still
connect and list the tools, but every tool call answers with these setup steps.

## Use it

You don't need to run anything from this repository. Point your MCP client at
the hosted server (Streamable HTTP) and send your key as a header:

```
URL:     https://liqflow.app/mcp
Header:  Authorization: Bearer lqf_YOUR_KEY      (or X-API-Key: lqf_YOUR_KEY)
```

Claude Code:

```bash
claude mcp add --scope user --transport http liqflow https://liqflow.app/mcp \
  --header "Authorization: Bearer lqf_YOUR_KEY"
```

Cursor, Windsurf, VS Code and other editors (`mcp.json`):

```json
{
  "mcpServers": {
    "liqflow": {
      "url": "https://liqflow.app/mcp",
      "headers": { "Authorization": "Bearer lqf_YOUR_KEY" }
    }
  }
}
```

Codex (`~/.codex/config.toml`, with `LIQFLOW_API_KEY` exported):

```toml
[mcp_servers.liqflow]
url = "https://liqflow.app/mcp"
bearer_token_env_var = "LIQFLOW_API_KEY"
```

Apps that only take a URL (ChatGPT developer mode, the Gemini app, Claude
surfaces without a header option) can use
`https://liqflow.app/mcp?api_key=lqf_YOUR_KEY` with no authentication. That URL
contains your key: keep it private, and revoke the key on the developers page
if it is ever shared.

Setup for every client is at <https://liqflow.app/docs#mcp>. The server is
listed in the official MCP Registry as `app.liqflow/liqflow`.

## Tools

| Group | Tools |
|---|---|
| Market | `market_overview`, `list_markets`, `open_interest_ranking`, `coin_snapshot`, `volume`, `funding`, `orderbook_depth`, `coin_history` |
| Liquidation levels | `liquidation_map`, `liquidation_clusters`, `stop_orders` |
| What happened | `recent_liquidations`, `liquidation_totals`, `cascades`, `events`, `explain_move` |
| Wallets and traders | `top_positions`, `wallet`, `leaderboard`, `cohort_positioning`, `cohort_bias_history`, `cohort_top_coins` |
| Hyperliquid and LiqFlow | `hyperliquid_info` (read-only `/info` via LiqFlow's node), `hyperliquid_volume_fees`, `node_status` |
| Charts | `get_chart` (branded PNG: liquidation heatmap, stops, cohorts, funding, volume, depth, book heatmap, wallet equity/PnL) |
| Email alerts | `alert_kinds`, `subscribe_alert`, `confirm_alert`, `list_alerts`, `create_alert`, `update_alert`, `check_alert`, `test_alert`, `alert_history`, `update_alert_settings`, `delete_alert`, `unsubscribe_alerts` |

Data tools are annotated read-only and return a compact JSON summary with a
`source` link back to the page or endpoint it came from. Alert tools act only
on the alerts of the email address that owns the API key (or an alert token
from LiqFlow's alert emails).

## What is in this repository

| File | |
|---|---|
| `backend/mcp_server/server.py` | The tools: their descriptions, arguments, and how each summarises the API response |
| `backend/mcp_server/upstream.py` | Calls to LiqFlow's HTTP APIs, and the API-key requirement (`require_key`) |
| `backend/mcp_server/auth.py` | Reads the caller's API key and IP from each request |
| `backend/mcp_server/alerts_auth.py` | Who owns which email alerts, and the guards on alert tools |
| `backend/mcp_server/test_mcp_server.py` | Unit tests (no network) |
| `backend/mcp_server/server.json` | The MCP Registry manifest |

This is a copy of the server's directory from LiqFlow's main codebase, kept
here so the code behind the hosted server can be read. It is not a standalone
product: the server reaches its data through LiqFlow's Data and Node APIs on
the same machine, which are not part of this repository, and two tools
(`get_chart`, `hyperliquid_volume_fees`) use LiqFlow backend modules that are
not here either. The public versions of the APIs are documented at
<https://liqflow.app/docs>.

The tests run on their own (the two that need LiqFlow's backend are skipped):

```bash
python -m venv venv && venv/bin/pip install -r backend/mcp_server/requirements.txt
PYTHONPATH=. venv/bin/python -m pytest -q backend/mcp_server
```

## Questions and problems

Open an issue here, or write to support@liqflow.app.
