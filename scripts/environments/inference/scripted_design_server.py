"""An OpenAI-compatible chat server that plays a scripted policy, to test the eval pipeline without a GPU.

    python scripts/environments/inference/scripted_design_server.py <test.jsonl> <test_long.jsonl> --port 8012

The request's model name picks the policy: `oracle` (reference_solutions, scores 1.0) or `no_edit` (always replies
{"edits": []}, scores the share of broken chains). The server keeps no state: it counts the tool replies so far.
A request that matches no row, such as an exam question, is answered "The answer is (A).".
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from halo.environments.tasks.design.reference_solutions import reference_calls, reference_reply

POLICIES = ("oracle", "no_edit")
served_rows = []  # the rows the server answers for, read at start


def find_row(messages):
    text = "\n".join(m.get("content") or "" for m in messages if m.get("role") == "user")
    return next((r for r in served_rows if r["prompt"] in text), None)


def next_move(row, messages, policy):
    """((tool name, arguments), None) for the next call, or (None, final reply text)."""
    if policy == "no_edit":
        return None, json.dumps({"edits": []})
    plan = reference_calls(row)
    done = sum(m.get("role") == "tool" for m in messages)
    return (plan[done], None) if done < len(plan) else (None, reference_reply(row))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", ""):
            return self.reply(200, {"status": "ok"})
        if self.path.startswith("/v1/models"):
            return self.reply(200, {"object": "list", "data": [{"id": p, "object": "model"} for p in POLICIES]})
        return self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self.reply(404, {"error": "not found"})
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        model, messages = request.get("model"), request.get("messages", [])
        if model not in POLICIES:
            return self.reply(400, {"error": f"unknown policy {model!r}; one of {list(POLICIES)}"})
        row = find_row(messages)
        call, text = (None, "The answer is (A).") if row is None else next_move(row, messages, model)
        message = {"role": "assistant", "content": text}
        if call is not None:
            name, args = call
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call-{time.monotonic_ns()}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        self.reply(
            200,
            {
                "id": f"chatcmpl-{time.monotonic_ns()}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "logprobs": None,
                        "finish_reason": "tool_calls" if call is not None else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", help="JSONL splits whose prompts the server should recognise")
    p.add_argument("--port", type=int, default=8012, help="port to serve the OpenAI-compatible endpoint on")
    a = p.parse_args()
    for path in a.datasets:
        with open(path) as f:
            served_rows.extend(json.loads(line) for line in f if line.strip())
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
