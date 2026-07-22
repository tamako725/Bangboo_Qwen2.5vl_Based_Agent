#!/usr/bin/env python3
"""Serve the combined local inference and simulation workspace."""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen


DASHBOARD_ROOT = Path(__file__).resolve().parent / "dashboard"


def service_ready(url: str, timeout: float = 1.5) -> bool:
    request = Request(url, headers={"User-Agent": "Bangboo-Dashboard/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 500
    except (HTTPError, URLError, OSError, TimeoutError):
        return False


class DashboardRequestHandler(SimpleHTTPRequestHandler):
    """Serve the dashboard shell and same-origin service status endpoint."""

    static_root: Path = DASHBOARD_ROOT
    model_health_url: str
    client_url: str
    simulation_url: str

    def log_message(self, format: str, *args) -> None:
        if urlparse(self.path).path == "/api/status" and len(args) >= 2 and args[1] == "200":
            return
        super().log_message(format, *args)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/config":
            self._send_json(
                HTTPStatus.OK,
                {
                    "model_health_url": self.model_health_url,
                    "client_url": self.client_url,
                    "simulation_url": self.simulation_url,
                },
            )
            return
        if path == "/api/status":
            checks = {
                "model": self.model_health_url,
                "client": self.client_url,
                "simulation": f"{self.simulation_url.rstrip('/')}/api/config",
            }
            statuses: dict[str, bool] = {}
            threads = []

            def check(name: str, url: str) -> None:
                statuses[name] = service_ready(url)

            for name, url in checks.items():
                thread = threading.Thread(target=check, args=(name, url))
                thread.start()
                threads.append(thread)
            for thread in threads:
                thread.join(timeout=2.0)
            self._send_json(
                HTTPStatus.OK,
                {name: statuses.get(name, False) for name in checks},
            )
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        requested = unquote(urlparse(path).path)
        relative = Path(requested.lstrip("/") or "index.html")
        candidate = (self.static_root / relative).resolve()
        if candidate == self.static_root or self.static_root in candidate.parents:
            return str(candidate)
        return str(self.static_root / "index.html")

    def _send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def open_browser(url: str) -> None:
    try:
        if not webbrowser.open_new_tab(url):
            print("[dashboard] 未找到可用浏览器，请手动打开工作台")
    except Exception as exc:
        print(f"[dashboard] 自动打开浏览器失败：{exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="邦布推理与仿真统一工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model-health-url", default="http://127.0.0.1:6008/health")
    parser.add_argument("--client-url", default="http://127.0.0.1:7864")
    parser.add_argument("--simulation-url", default="http://127.0.0.1:8765")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not (DASHBOARD_ROOT / "index.html").is_file():
        raise SystemExit(f"统一工作台静态文件缺失：{DASHBOARD_ROOT}")

    DashboardRequestHandler.model_health_url = args.model_health_url
    DashboardRequestHandler.client_url = args.client_url.rstrip("/")
    DashboardRequestHandler.simulation_url = args.simulation_url.rstrip("/")
    server = ThreadingHTTPServer((args.host, args.port), DashboardRequestHandler)
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    browser_url = f"http://{browser_host}:{args.port}"
    print(f"[dashboard] 统一工作台：{browser_url}")
    print(f"[dashboard] 推理端：{DashboardRequestHandler.client_url}")
    print(f"[dashboard] 仿真端：{DashboardRequestHandler.simulation_url}")
    if not args.no_browser:
        open_browser(browser_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] 已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
