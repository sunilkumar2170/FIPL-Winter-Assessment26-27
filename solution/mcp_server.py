"""Minimal MCP server over stdio (JSON-RPC 2.0, one message per line).

    python -m solution.mcp_server

Tools:
  search_knowledge_base  - top matching past tickets / module notes
  analyse_ticket         - runs the assistant on a ticket and returns the
                           view for a given role (same rules as `view`)

No SDK needed, the protocol part we use is small. The tools never return the
developer fix unless role=developer and user == assigned_to, same as the CLI.
"""
import json
import sys

from solution.pipeline import Assistant
from solution.privacy import ROLES, build_view

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "search_knowledge_base",
        "description": "Search past support tickets and module notes. Returns ids, scores and the "
                       "public part of each answer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "analyse_ticket",
        "description": "Analyse one support ticket and return what the given viewer is allowed to see.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "module": {"type": ["string", "null"]},
                "role": {"type": "string", "enum": list(ROLES), "default": "support"},
                "user": {"type": "string"},
                "assigned_to": {"type": "string"},
            },
            "required": ["subject", "description"],
        },
    },
]


class Server:
    def __init__(self):
        self._bot = None

    @property
    def bot(self):
        if self._bot is None:  # load the index on first use, keeps startup fast
            self._bot = Assistant()
        return self._bot

    def handle(self, msg):
        method = msg.get("method")
        if method == "initialize":
            return {"protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "erp-ticket-assistant", "version": "0.1"}}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                data = self.call(name, args)
                return {"content": [{"type": "text", "text": json.dumps(data, indent=2)}]}
            except Exception as e:
                return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
        if method == "ping":
            return {}
        raise LookupError(method)

    def call(self, name, args):
        if name == "search_knowledge_base":
            k = max(1, min(int(args.get("top_k", 5)), 10))
            hits, _ = self.bot.searcher.search(args["query"], top_k=k)
            return [{"id": h["id"], "chunk": h["key"], "score": h["score"],
                     "problem": h["doc"]["problem"], "answer": h["doc"]["public_text"],
                     "needs_developer": h["doc"]["requires_dev"]} for h in hits]
        if name == "analyse_ticket":
            ticket = {
                "ticket_id": args.get("ticket_id") or "T-0000",
                "created_at": "", "client_id": "mcp",
                "subject": args.get("subject", ""),
                "description": args.get("description", ""),
                "module": args.get("module"),
                "attachments_text": None,
            }
            pred = self.bot.predict(ticket)
            return build_view(pred, args.get("role", "support"), args.get("user"), args.get("assigned_to"))
        raise ValueError(f"unknown tool {name}")


def main():
    server = Server()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in msg:  # notification, e.g. notifications/initialized
            continue
        try:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": server.handle(msg)}
        except LookupError as e:
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "error": {"code": -32601, "message": f"method not found: {e}"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
