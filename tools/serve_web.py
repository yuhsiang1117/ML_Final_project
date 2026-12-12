"""不用 Docker 預覽前端的本機靜態伺服器，只服務 web/，沒有 /api。

連不到後端時前端會自動切換成示範模式，由瀏覽器估算結果。要接上真的 API 請用 Docker（見 README）。

直接用 python -m http.server 會有兩個問題：
1. 它的連線佇列只有 5、每個請求結束就斷線，瀏覽器同時抓十幾個 ES module 時，
   有幾個會收到 ERR_CONNECTION_RESET，整個 app 就載不起來。
2. 它不送 Cache-Control，瀏覽器會用啟發式快取，改完程式後可能混用新舊 JS 模組。

這裡把佇列調大、保持連線，並和 docker/Caddyfile 一樣送 Cache-Control: no-cache
（每次都向伺服器確認，檔案沒變就回 304，不會重抓）。

用法：python3 tools/serve_web.py [port] [目錄]
預設 port 5180、目錄是 repo 的 web/，開 http://localhost:5180 即可。
"""
import functools
import http.server
import sys
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class Handler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Windows 的登錄檔可能把 .js 對應成 text/plain，瀏覽器會拒絕當成 module 執行
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".json": "application/json",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        # 只印 4xx／5xx，正常請求不洗版
        if len(args) > 1 and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5180
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else WEB_DIR
    handler = functools.partial(Handler, directory=str(root))
    with Server(("127.0.0.1", port), handler) as httpd:
        print(f"serving {root} on http://localhost:{port}（Ctrl+C 停止）", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
