#!/usr/bin/env python3
"""Fallback runner & local HTTP proxy over Colab's Jupyter WebSocket.

Used automatically by gpu-chat.sh when a Colab runtime does not expose
/colab/ssh (HTTP 404). Starts the remote server script via the Colab
kernel and forwards local 127.0.0.1:<local-port> to remote 127.0.0.1:8000
over an authenticated Jupyter Comm channel (supports full SSE streaming).
"""

from __future__ import annotations

import base64
import http.server
import json
import os
import queue
import requests
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from colab_cli.runtime import ColabRuntime
from colab_cli.state import StateStore

COMM_TARGET = "colab_hf_http_proxy"

REMOTE_AGENT_CODE = r'''
import base64
import http.client
import os
import subprocess
import threading
import time
import urllib.request

_ip = get_ipython()
_COMM_TARGET = "colab_hf_http_proxy"
_LOG_PATH = "/content/colab-hf-chat-remote.log"
_ACTIVE_COMMS = {}
_REMOTE_PROC = None

def _handle_http_req(comm, msg_data):
    req_id = msg_data["id"]
    method = msg_data["method"]
    path = msg_data["path"]
    headers = msg_data.get("headers") or {}
    body = base64.b64decode(msg_data.get("body_b64") or "")
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
        conn.request(method, path, body=body if body else None, headers=headers)
        resp = conn.getresponse()
        resp_headers = []
        for k, v in resp.getheaders():
            kl = k.lower()
            if kl in ("transfer-encoding", "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"):
                continue
            resp_headers.append([k, v])
        comm.send({
            "type": "head",
            "id": req_id,
            "status": resp.status,
            "reason": resp.reason,
            "headers": resp_headers,
        })
        while True:
            chunk = resp.read1(16384) if hasattr(resp, "read1") else resp.read(16384)
            if not chunk:
                break
            comm.send({
                "type": "chunk",
                "id": req_id,
                "data_b64": base64.b64encode(chunk).decode("ascii"),
            })
        comm.send({"type": "end", "id": req_id})
    except Exception as exc:
        try:
            comm.send({"type": "err", "id": req_id, "message": str(exc)})
        except Exception:
            pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

def _on_comm_open(comm, open_msg):
    _ACTIVE_COMMS[comm.comm_id] = comm
    @comm.on_msg
    def _on_msg(msg):
        data = msg.get("content", {}).get("data") or {}
        mtype = data.get("type")
        if mtype == "req":
            t = threading.Thread(target=_handle_http_req, args=(comm, data), daemon=True)
            t.start()
        elif mtype == "poll":
            pos = int(data.get("pos") or 0)
            text = ""
            new_pos = pos
            if os.path.exists(_LOG_PATH):
                try:
                    with open(_LOG_PATH, "rb") as _f:
                        _f.seek(pos)
                        chunk = _f.read(65536)
                        new_pos = _f.tell()
                        text = chunk.decode("utf-8", errors="replace")
                except Exception:
                    pass
            rc = _REMOTE_PROC.poll() if _REMOTE_PROC is not None else None
            comm.send({"type": "poll_resp", "id": data.get("id"), "pos": new_pos, "text": text, "rc": rc})
        elif mtype == "ping":
            comm.send({"type": "pong", "id": data.get("id")})
    @comm.on_close
    def _on_close(msg):
        _ACTIVE_COMMS.pop(comm.comm_id, None)
    comm.send({"type": "ready"})

_ip.kernel.comm_manager.register_target(_COMM_TARGET, _on_comm_open)

# Start remote server script if requested
_script_path = os.environ.get("COLAB_HF_REMOTE_SCRIPT", "")
if _script_path and os.path.exists(_script_path):
    _args = json.loads(os.environ.get("COLAB_HF_REMOTE_ARGS", "[]"))
    _log_f = open(_LOG_PATH, "wb")
    _REMOTE_PROC = subprocess.Popen(
        ["bash", _script_path, *_args],
        stdout=_log_f,
        stderr=subprocess.STDOUT,
    )
    print(f"COLAB_HF_PROXY_READY pid={_REMOTE_PROC.pid}", flush=True)
else:
    print("COLAB_HF_PROXY_READY pid=0", flush=True)
'''


class JupyterHttpBridge:
    def __init__(self, runtime: ColabRuntime):
        self.runtime = runtime
        self.comm_id = uuid.uuid4().hex
        self.ready_ev = threading.Event()
        self.closed_ev = threading.Event()
        self._pending: dict[str, queue.Queue] = {}
        self._lock = threading.Lock()
        self._wsclient = None

    def start(self) -> None:
        kc = self.runtime.kernel_client
        wsclient = kc._manager.client
        self._wsclient = wsclient
        orig_on_message = wsclient.kernel_socket.on_message

        from jupyter_kernel_client.wsclient import (
            JupyterSubprotocol,
            deserialize_msg_from_ws_default,
            deserialize_msg_from_ws_v1,
        )

        def hooked_on_message(s_ws, raw_msg):
            try:
                if wsclient._subprotocol == JupyterSubprotocol.DEFAULT:
                    msg = deserialize_msg_from_ws_default(raw_msg)
                elif wsclient._subprotocol == JupyterSubprotocol.V1:
                    _, msg_list = deserialize_msg_from_ws_v1(raw_msg)
                    msg = wsclient.session.deserialize(msg_list)
                else:
                    msg = None

                if msg and msg.get("msg_type") == "comm_msg":
                    content = msg.get("content") or {}
                    if content.get("comm_id") == self.comm_id:
                        data = content.get("data") or {}
                        mtype = data.get("type")
                        if mtype == "ready":
                            self.ready_ev.set()
                            return
                        req_id = data.get("id")
                        if req_id:
                            with self._lock:
                                q = self._pending.get(req_id)
                            if q is not None:
                                q.put(data)
                        return
            except Exception:
                pass
            return orig_on_message(s_ws, raw_msg)

        wsclient.kernel_socket.on_message = hooked_on_message

        open_msg = wsclient.session.msg(
            "comm_open",
            content={
                "comm_id": self.comm_id,
                "target_name": COMM_TARGET,
                "data": {},
            },
        )
        wsclient.shell_channel.send(open_msg)
        if not self.ready_ev.wait(timeout=20):
            raise RuntimeError("Timed out waiting for remote Jupyter HTTP proxy comm.")

    def request(self, method: str, path: str, headers: dict[str, str], body: bytes) -> queue.Queue:
        req_id = uuid.uuid4().hex
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._pending[req_id] = q
        msg = self._wsclient.session.msg(
            "comm_msg",
            content={
                "comm_id": self.comm_id,
                "data": {
                    "type": "req",
                    "id": req_id,
                    "method": method,
                    "path": path,
                    "headers": headers,
                    "body_b64": base64.b64encode(body).decode("ascii") if body else "",
                },
            },
        )
        self._wsclient.shell_channel.send(msg)
        return q

    def poll_remote(self, pos: int, timeout: float = 15.0) -> dict | None:
        req_id = uuid.uuid4().hex
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._pending[req_id] = q
        try:
            msg = self._wsclient.session.msg(
                "comm_msg",
                content={
                    "comm_id": self.comm_id,
                    "data": {"type": "poll", "id": req_id, "pos": pos},
                },
            )
            self._wsclient.shell_channel.send(msg)
            return q.get(timeout=timeout)
        except Exception:
            return None
        finally:
            self.finish_request(req_id)

    def finish_request(self, req_id: str) -> None:
        with self._lock:
            self._pending.pop(req_id, None)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(bridge: JupyterHttpBridge):
    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "proxy-connection", "keep-alive", "transfer-encoding"):
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = "127.0.0.1:8000"

            q = bridge.request(self.command, self.path, fwd_headers, body)
            req_id = None
            sent_head = False
            use_chunked = False
            try:
                while True:
                    item = q.get(timeout=600)
                    req_id = item.get("id", req_id)
                    mtype = item.get("type")
                    if mtype == "head":
                        status = int(item.get("status", 200))
                        reason = item.get("reason") or ""
                        self.send_response(status, reason)
                        has_cl = False
                        for k, v in item.get("headers") or []:
                            if k.lower() == "content-length":
                                has_cl = True
                            self.send_header(k, v)
                        if not has_cl:
                            self.send_header("Transfer-Encoding", "chunked")
                            use_chunked = True
                        self.send_header("Connection", "close")
                        self.end_headers()
                        sent_head = True
                    elif mtype == "chunk":
                        data = base64.b64decode(item.get("data_b64") or "")
                        if not data:
                            continue
                        if use_chunked:
                            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        else:
                            self.wfile.write(data)
                        self.wfile.flush()
                    elif mtype == "end":
                        if use_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        break
                    elif mtype == "err":
                        err_msg = (item.get("message") or "Upstream error").encode("utf-8")
                        if not sent_head:
                            self.send_response(502, "Bad Gateway")
                            self.send_header("Content-Type", "text/plain; charset=utf-8")
                            self.send_header("Content-Length", str(len(err_msg)))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(err_msg)
                            self.wfile.flush()
                        break
            except Exception as exc:
                if not sent_head:
                    err_msg = str(exc).encode("utf-8")
                    try:
                        self.send_response(502, "Bad Gateway")
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(err_msg)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(err_msg)
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                if req_id:
                    bridge.finish_request(req_id)

        def do_GET(self):
            self._forward()

        def do_POST(self):
            self._forward()

        def do_PUT(self):
            self._forward()

        def do_DELETE(self):
            self._forward()

        def do_OPTIONS(self):
            self._forward()

        def log_message(self, format, *args):
            pass

    return ProxyHandler


def tail_remote_log(colab_bin: str, session_name: str, stop_ev: threading.Event) -> None:
    """Periodically fetch new lines from /content/colab-hf-chat-remote.log."""
    offset = 0
    while not stop_ev.is_set():
        stop_ev.wait(4.0)
        if stop_ev.is_set():
            break
        # Read log via simple HTTP probe or skip if noisy; keep quiet once ready
        break


def main() -> int:
    if len(sys.argv) < 5:
        print(
            "Usage: colab-proxy.py <session> <local-port> <remote-script-local-path> <model> [tokenizer] [context]",
            file=sys.stderr,
        )
        return 2

    session_name = sys.argv[1]
    local_port = int(sys.argv[2])
    local_script_path = sys.argv[3]
    remote_args = sys.argv[4:]
    colab_bin = os.environ.get("COLAB_BIN", "colab")

    store = StateStore()
    sess = store.get(session_name)
    if not sess:
        print(f"找不到 Colab 会话 {session_name}。", file=sys.stderr)
        return 1

    # Read local server script and transfer directly via kernel (avoids `colab upload` /api/contents 404s)
    remote_script = ""
    script_b64 = ""
    if local_script_path != "-":
        remote_script = "/content/colab-hf-chat-server.sh"
        with open(local_script_path, "rb") as sf:
            script_b64 = base64.b64encode(sf.read()).decode("ascii")

    # Wait for Colab runtime proxy HTTP endpoint to become routable (new GPU runtimes
    # in some regions return transient HTTP 404/502/503 for 5-25s after Session READY).
    probe_url = sess.url.rstrip("/") + "/api/sessions"
    probe_deadline = time.time() + 60
    last_probe_err = None
    while time.time() < probe_deadline:
        try:
            resp = requests.get(
                probe_url,
                headers={
                    "X-Colab-Runtime-Proxy-Token": sess.token,
                    "X-Colab-Client-Agent": "colab-cli",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                last_probe_err = None
                break
            last_probe_err = f"HTTP {resp.status_code}"
            if resp.status_code not in (404, 502, 503, 504):
                break
        except Exception as exc:
            last_probe_err = str(exc)
        time.sleep(2)
    if last_probe_err is not None:
        print(
            f"等待 Colab 运行时网关就绪失败（{sess.url} -> {last_probe_err}）。\n"
            "该节点（常见于部分区域 L4 节点池异常）当前不可达，请重新运行以分配新节点。",
            file=sys.stderr,
        )
        return 1

    runtime = ColabRuntime(
        url=sess.url,
        token=sess.token,
        session_name=session_name,
        kernel_id=sess.kernel_id,
        session_id=sess.session_id,
    )

    # Inject env vars + write remote script + register comm target + start remote server script
    env_setup_lines = ["import base64, json, os"]
    for key in ("HF_XET_HIGH_PERFORMANCE", "HF_TOKEN", "HF_ENDPOINT", "STRATA_SM89_PERF"):
        val = os.environ.get(key)
        if val is not None:
            env_setup_lines.append(f"os.environ[{key!r}] = {val!r}")
    if remote_script:
        env_setup_lines.append("os.makedirs('/content', exist_ok=True)")
        env_setup_lines.append(
            f"open({remote_script!r}, 'wb').write(base64.b64decode({script_b64!r}))"
        )
        env_setup_lines.append(f"os.chmod({remote_script!r}, 0o755)")
        env_setup_lines.append(f"os.environ['COLAB_HF_REMOTE_SCRIPT'] = {remote_script!r}")
        env_setup_lines.append(f"os.environ['COLAB_HF_REMOTE_ARGS'] = {json.dumps(remote_args)!r}")
    setup_code = "\n".join(env_setup_lines) + "\n" + REMOTE_AGENT_CODE

    outputs = runtime.execute_code(setup_code, timeout=60)
    for item in outputs or []:
        if item.get("output_type") == "error":
            tb = "\n".join(item.get("traceback") or [])
            print(f"远程代理初始化失败: {item.get('ename')}: {item.get('evalue')}\n{tb}", file=sys.stderr)
            return 1

    # Persist kernel_id/session_id if newly created
    if runtime.kernel_id and runtime.kernel_id != sess.kernel_id:
        sess.kernel_id = runtime.kernel_id
        sess.session_id = runtime.session_id
        store.add(sess)

    bridge = JupyterHttpBridge(runtime)
    bridge.start()

    server = ThreadingHTTPServer(("127.0.0.1", local_port), make_handler(bridge))

    stop_ev = threading.Event()
    exit_code = [0]

    def _handle_sig(signum, frame):
        stop_ev.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(f"Jupyter 代理通道已就绪：127.0.0.1:{local_port} -> Colab 127.0.0.1:8000", flush=True)

    # Stream remote startup log lines & watch remote process via comm_msg
    def _watch_remote():
        pos = 0
        while not stop_ev.is_set():
            resp = bridge.poll_remote(pos)
            if resp:
                pos = int(resp.get("pos", pos))
                text = resp.get("text") or ""
                if text:
                    for line in text.splitlines():
                        if line.strip() and not line.startswith("[#"):
                            print(line, flush=True)
                rc = resp.get("rc")
                if rc is not None:
                    exit_code[0] = int(rc) if int(rc) != 0 else 1
                    stop_ev.set()
                    threading.Thread(target=server.shutdown, daemon=True).start()
                    break
            stop_ev.wait(4.0)

    if remote_script:
        threading.Thread(target=_watch_remote, daemon=True).start()

    try:
        server.serve_forever()
    finally:
        stop_ev.set()
        server.server_close()
    return exit_code[0]


if __name__ == "__main__":
    raise SystemExit(main())
