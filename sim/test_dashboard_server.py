import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

from sim.dashboard_server import DashboardRequestHandler, service_ready


class ReadyHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format, *args):
        pass


class DashboardServerTests(unittest.TestCase):
    def setUp(self):
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), ReadyHandler)
        self.backend_thread = threading.Thread(target=self.backend.serve_forever, daemon=True)
        self.backend_thread.start()
        backend_url = f"http://127.0.0.1:{self.backend.server_port}"

        DashboardRequestHandler.model_health_url = backend_url
        DashboardRequestHandler.client_url = backend_url
        DashboardRequestHandler.simulation_url = backend_url
        self.dashboard = ThreadingHTTPServer(("127.0.0.1", 0), DashboardRequestHandler)
        self.dashboard_thread = threading.Thread(
            target=self.dashboard.serve_forever,
            daemon=True,
        )
        self.dashboard_thread.start()
        self.dashboard_url = f"http://127.0.0.1:{self.dashboard.server_port}"

    def tearDown(self):
        self.dashboard.shutdown()
        self.dashboard.server_close()
        self.backend.shutdown()
        self.backend.server_close()

    def get_json(self, path):
        with urlopen(f"{self.dashboard_url}{path}", timeout=3) as response:
            self.assertEqual(response.status, 200)
            return json.load(response)

    def test_config_exposes_embedded_service_urls(self):
        config = self.get_json("/api/config")
        self.assertEqual(config["client_url"], DashboardRequestHandler.client_url)
        self.assertEqual(config["simulation_url"], DashboardRequestHandler.simulation_url)

    def test_status_checks_all_services(self):
        self.assertEqual(
            self.get_json("/api/status"),
            {"model": True, "client": True, "simulation": True},
        )

    def test_static_dashboard_is_served(self):
        with urlopen(f"{self.dashboard_url}/", timeout=3) as response:
            body = response.read().decode("utf-8")
        self.assertIn("邦布 · 推理与仿真工作台", body)
        self.assertIn('id="client-frame"', body)
        self.assertIn('id="simulation-frame"', body)

    def test_service_ready_returns_false_for_closed_port(self):
        self.assertFalse(service_ready("http://127.0.0.1:1", timeout=0.1))


if __name__ == "__main__":
    unittest.main()
