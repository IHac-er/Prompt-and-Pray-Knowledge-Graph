"""Local web server + launcher for the Knowledge Graph Explorer GUI.

Uses only the standard library.  It serves one page (``static/index.html``) and a
small JSON API on 127.0.0.1 (this computer only).  ``main()`` loads (or, on first
run, builds) the graph, starts the server and opens an app-style window.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import networkx as nx

from src import app_core, nl_query
from src.graph_builder import load_graph, run_build

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
SETTINGS_FILE = ROOT / "settings.json"
CDN_JS = "https://cdn.jsdelivr.net/npm/vis-network@9.1.2/standalone/umd/vis-network.min.js"
CDN_CSS = "https://cdn.jsdelivr.net/npm/vis-network@9.1.2/dist/dist/vis-network.min.css"
MAX_BODY = 1_000_000


class AppState:
    """Everything the request handlers share (read-only except the AI settings)."""

    def __init__(self, G: nx.MultiDiGraph, H: nx.Graph, settings_path: Path = SETTINGS_FILE):
        self.G, self.H = G, H
        self.meta = app_core.app_meta(G, H)
        self.settings_path = settings_path
        self.settings = nl_query.load_settings(settings_path)
        self.field_labels = [f["label"] for f in self.meta["fields"]]
        self.stop_requested = threading.Event()

    def settings_json(self) -> dict:
        s = self.settings
        return {"ok": True, "base_url": s.base_url, "model": s.model,
                "has_key": bool(s.api_key),
                "key_hint": ("..." + s.api_key[-4:]) if len(s.api_key) > 8 else "",
                "configured": s.configured, "presets": nl_query.PRESETS}


def find_vis_assets() -> tuple[Path | None, Path | None]:
    """Locate the vis-network files shipped inside the pyvis package (works offline)."""
    try:
        import pyvis
    except ImportError:
        return None, None
    root = Path(pyvis.__file__).resolve().parent
    js = next(root.rglob("vis-network.min.js"), None)
    css = next(root.rglob("vis-network.min.css"), None) or next(root.rglob("vis-network.css"), None)
    return js, css


class Handler(BaseHTTPRequestHandler):
    state: AppState                       # set by make_server
    server_version = "DSKGExplorer/1.0"

    # ---- plumbing
    def log_message(self, fmt: str, *args) -> None:       # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _file(self, path: Path, ctype: str) -> None:
        try:
            self._send(200, path.read_bytes(), ctype)
        except OSError:
            self._send(404, b"Not found", "text/plain")

    def _vis(self, kind: str) -> None:
        js, css = find_vis_assets()
        local = js if kind == "js" else css
        if local and local.exists():
            self._file(local, "application/javascript" if kind == "js" else "text/css")
        else:                                              # needs internet, still works
            self._send(302, b"", "text/plain", {"Location": CDN_JS if kind == "js" else CDN_CSS})

    # ---- routing
    def do_GET(self) -> None:
        url = urlparse(self.path)
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                self._file(STATIC / "index.html", "text/html; charset=utf-8")
            elif url.path == "/vis.js":
                self._vis("js")
            elif url.path == "/vis.css":
                self._vis("css")
            elif url.path.startswith("/api/"):
                self._api("GET", url.path, params, {})
            else:
                self._send(404, b"Not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        url = urlparse(self.path)
        try:
            length = min(int(self.headers.get("Content-Length") or 0), MAX_BODY)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except (ValueError, UnicodeDecodeError) as exc:
            return self._json({"ok": False, "error": f"Bad request: {exc}"}, 400)
        try:
            self._api("POST", url.path, {}, body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _api(self, method: str, path: str, q: dict, body: dict) -> None:
        st = self.state
        try:
            if method == "GET" and path == "/api/meta":
                return self._json({"ok": True, **st.meta, "ai": st.settings_json()})
            if method == "GET" and path == "/api/scene":
                return self._json(app_core.build_scene(st.G, st.H, q.get("view", "overview"), q))
            if method == "GET" and path == "/api/suggest":
                return self._json({"ok": True, "items": app_core.suggest_datasets(st.G, q.get("q", ""))})
            if method == "GET" and path == "/api/settings":
                return self._json(st.settings_json())
            if method == "POST" and path == "/api/ask":
                question = str(body.get("question") or "").strip()[:500]
                if not question:
                    return self._json({"ok": False, "error": "Please type a question."}, 400)
                info = nl_query.parse_question(st.G, question, st.settings)
                parsed = info["parsed"]
                args = {**parsed, "spacing": body.get("spacing", 1.0)}
                res = app_core.run_action(st.G, st.H, parsed["action"], args)
                res.update(mode=info["mode"], parsed=parsed, warning=info["warning"],
                           question=question)
                return self._json(res)
            if method == "POST" and path == "/api/action":
                args = body.get("args") if isinstance(body.get("args"), dict) else {}
                return self._json(app_core.run_action(st.G, st.H, str(body.get("action")), args))
            if method == "POST" and path == "/api/settings":
                s = st.settings
                new = nl_query.LLMSettings(
                    str(body.get("base_url", s.base_url)).strip(),
                    (str(body.get("api_key") or "").strip() or s.api_key),   # blank = keep
                    str(body.get("model", s.model)).strip())
                st.settings = new
                nl_query.save_settings(st.settings_path, new)
                return self._json(st.settings_json())
            if method == "POST" and path == "/api/settings/test":
                try:
                    cmd = nl_query.llm_parse("Compare ImageNet and CIFAR-10", st.settings,
                                             st.field_labels)
                    return self._json({"ok": True, "parsed": cmd})
                except nl_query.LLMError as exc:
                    return self._json({"ok": False, "error": str(exc)})
            if method == "POST" and path == "/api/shutdown":
                st.stop_requested.set()
                self._json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            self._json({"ok": False, "error": f"Unknown endpoint {path}"}, 404)
        except ValueError as exc:                                  # bad user input
            self._json({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:                                   # a bug: tell the user, keep running
            traceback.print_exc()
            self._json({"ok": False, "error": f"Internal error: {exc}"}, 500)


def make_server(state: AppState, host: str = "127.0.0.1", port: int = 8765,
                tries: int = 20) -> ThreadingHTTPServer:
    """Bind the first free port from ``port`` upward (port 0 = any free port)."""
    handler = type("BoundHandler", (Handler,), {"state": state})
    last: OSError | None = None
    for p in ([0] if port == 0 else range(port, port + tries)):
        try:
            server = ThreadingHTTPServer((host, p), handler)
            server.daemon_threads = True
            return server
        except OSError as exc:
            last = exc
    raise OSError(f"No free port found starting at {port}: {last}")


def open_app_window(url: str) -> None:
    """Open ``url`` in a chrome-less Edge/Chrome app window; fall back to the browser."""
    if sys.platform == "win32":
        pf = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for base in pf:
            for rel in (r"Microsoft\Edge\Application\msedge.exe",
                        r"Google\Chrome\Application\chrome.exe"):
                exe = Path(base) / rel
                if base and exe.exists():
                    try:
                        subprocess.Popen([str(exe), f"--app={url}", "--window-size=1600,950"])
                        return
                    except OSError:
                        pass
    webbrowser.open(url)


def ensure_graph(graph_path: Path, nt_path: Path) -> None:
    """Build the graph on first run if only the raw dump is present."""
    if graph_path.exists():
        return
    if not nt_path.exists():
        raise FileNotFoundError(
            f"Neither {graph_path} nor {nt_path} exists.\n"
            "Copy DSKG.nt into data\\raw\\ and start the app again.")
    print("First run: building the knowledge graph from DSKG.nt (about 1-2 minutes)...")
    run_build(nt_path, graph_path.parent, ROOT / "data" / "field_labels.csv")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DSKG Knowledge Graph Explorer (GUI)")
    ap.add_argument("--graph", type=Path, default=ROOT / "data" / "processed" / "kg.pkl")
    ap.add_argument("--nt", type=Path, default=ROOT / "data" / "raw" / "DSKG.nt")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-window", action="store_true", help="do not open a window")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    print("=" * 60 + "\n  DSKG Knowledge Graph Explorer\n" + "=" * 60)
    try:
        ensure_graph(args.graph, args.nt)
        print("Loading the graph (about 10-20 seconds)...")
        G, H = load_graph(args.graph)
        state = AppState(G, H)
        server = make_server(state, port=args.port)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Ready: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges.")
    print(f"The app is running at {url}")
    print("Leave this window open while you use it. Press Ctrl+C here (or use the Exit "
          "button in the app) to stop.")
    if not args.no_window:
        open_app_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print("Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
