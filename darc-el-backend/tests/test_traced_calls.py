"""The chat calls of a Trace through the real Langfuse SDK and a Provider on this machine: what the
Provider receives, and what Langfuse would."""

import json
import os
import subprocess
import sys
import unittest

from tests.paths import BACKEND_ROOT

# Runs in its own process: the SDK's OpenAI integration patches `openai` for good.
TRACED_ASK = """
import functools, json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

answers = ["nonsense", json.dumps({"reported": False, "values": []})]
received = []

class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        message = {"role": "assistant", "content": answers[len(received) - 1]}
        body = json.dumps({
            "id": "1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

exporter = InMemorySpanExporter()
langfuse.Langfuse = functools.partial(
    langfuse.Langfuse, span_exporter=exporter, tracer_provider=TracerProvider()
)

from analysis import PropertyAsker
from infra import tracing
from tests.fakes import CHAT_PARAMETERS, config_prompt_set_map
from vocabulary import Property

server = HTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=server.serve_forever, daemon=True).start()
client = tracing.openai_client(
    f"http://127.0.0.1:{server.server_port}/v1", "key", traced=True, client_retries=False
)
asker = PropertyAsker(client, "m", **{**CHAT_PARAMETERS, "top_k": 20})
with tracing.trace_scope("analysis", prompt={"name": "overpotential", "version": 3}):
    asker.ask(config_prompt_set_map()[Property.OVERPOTENTIAL], "text", page=4)
tracing.stop_tracing()
server.shutdown()

spans = [
    {
        "name": span.name,
        "trace": span.context.trace_id,
        "error": not span.status.is_unset and not span.status.is_ok,
        "attributes": {k: v for k, v in span.attributes.items() if isinstance(v, (str, int))},
    }
    for span in exporter.get_finished_spans()
]
print(json.dumps({"received": received, "spans": spans}))
"""


class TracedCallsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = BACKEND_ROOT / "src"
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(str, (source, source / "darc-el", BACKEND_ROOT))),
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "http://127.0.0.1:1",
        }
        run = subprocess.run(
            [sys.executable, "-c", TRACED_ASK],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr
        result = json.loads(run.stdout.splitlines()[-1])
        cls.received = result["received"]
        cls.spans = result["spans"]

    def metadata(self, span, key):
        value = span["attributes"].get(f"langfuse.observation.metadata.{key}")
        return None if value is None else json.loads(value)

    def test_the_provider_receives_only_the_request(self):
        self.assertEqual(len(self.received), 2)
        for body in self.received:
            self.assertEqual(
                set(body),
                {"model", "messages", "max_tokens", "temperature", "top_k", "response_format"},
            )

    def test_an_unusable_answer_and_a_good_one_are_two_calls_and_one_event(self):
        kinds = [
            (span["name"], span["attributes"]["langfuse.observation.type"]) for span in self.spans
        ]
        self.assertEqual(
            kinds,
            [
                ("overpotential", "generation"),
                ("unusable-answer", "event"),
                ("overpotential", "generation"),
                ("analysis", "span"),
            ],
        )
        self.assertEqual(len({span["trace"] for span in self.spans}), 1)
        self.assertEqual([span["error"] for span in self.spans], [False] * 4)
        event = self.spans[1]
        self.assertEqual(event["attributes"]["langfuse.observation.level"], "WARNING")
        self.assertIn("not JSON", event["attributes"]["langfuse.observation.status_message"])
        self.assertEqual(self.metadata(event, "finish_reason"), "stop")

    def test_the_calls_show_page_attempt_and_the_parameters_sent(self):
        calls = [span for span in self.spans if span["name"] == "overpotential"]
        self.assertEqual([self.metadata(call, "page") for call in calls], [4, 4])
        self.assertEqual([self.metadata(call, "attempt") for call in calls], [1, 2])
        self.assertEqual(
            self.metadata(calls[0], "sent_parameters"),
            {"temperature": 0.0, "max_tokens": 2048, "top_k": 20},
        )

    def test_every_call_is_linked_to_the_prompt_of_its_trace(self):
        calls = [span["attributes"] for span in self.spans if span["name"] == "overpotential"]
        self.assertEqual(
            [
                (
                    call.get("langfuse.observation.prompt.name"),
                    call.get("langfuse.observation.prompt.version"),
                )
                for call in calls
            ],
            [("overpotential", 3)] * 2,
        )


if __name__ == "__main__":
    unittest.main()
