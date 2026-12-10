"""Export: trace files go to an OpenTelemetry collector over OTLP/HTTP, one POST per line."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from saarthi.core.export import export_file
from tests.fake_client import FakeClient, reply
from tests.support import UTC, AgentRunTestCase


class TestExport(AgentRunTestCase):
    def start_collector(self):
        received = []

        class Collector(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.path, self.headers["Content-Type"], json.loads(body)))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Collector)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}", received

    def test_posts_each_line_to_v1_traces(self):
        endpoint, received = self.start_collector()
        o = self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("ok")))
        sent = export_file(self.tracer.path(o.trace_id), endpoint)
        self.assertEqual(sent, 6)  # 2 validations, 2 chats, 1 tool, 1 agent span
        self.assertTrue(all(path == "/v1/traces" and ctype == "application/json"
                            for path, ctype, _ in received))
        self.assertIn("resourceSpans", received[0][2])


if __name__ == "__main__":
    unittest.main()
