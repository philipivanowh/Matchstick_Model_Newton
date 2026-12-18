"""Send numpy arrays between two processes over TCP.

live_scene.py (in Docker) sends; live_view.py (Polyscope, on the host) receives. Each
message is an np.savez payload prefixed with its length. Only numpy and the standard
library are used, so the viewer side needs neither Newton nor Warp.
"""

import io
import socket
import struct
import time

import numpy as np

PORT = 8080  # published by run.sh when --viewer is passed


def send(sock, **arrays):
    """Send the arrays as one length-prefixed .npz message."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    sock.sendall(struct.pack("!Q", len(data)) + data)  # !Q: 8-byte unsigned, network byte order


def _recv_exact(sock, n):
    """Read exactly n bytes; TCP may deliver them in pieces."""
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def recv(sock):
    """Receive one message as {name: array}. Pickled objects are rejected."""
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    with np.load(io.BytesIO(_recv_exact(sock, n)), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def wait_for_viewer(port=PORT):
    """Simulation side: listen and return the connection once a viewer joins."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))  # all interfaces, for Docker's port forward
    server.listen(1)
    print(f"waiting for the Polyscope viewer on port {port} (run live_view.py on your Mac)", flush=True)
    sock, _ = server.accept()
    server.close()
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # no Nagle delay for small frames
    return sock


def connect(host="localhost", port=PORT, timeout=300.0):
    """Viewer side: connect and receive the first message (the scene), retrying until the
    simulation is ready. Returns (socket, scene)."""
    deadline = time.time() + timeout
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.settimeout(None)  # blocking from here on
            return sock, recv(sock)
        except OSError:  # not up yet; Docker's port forward may accept and then drop
            if time.time() > deadline:
                raise
            time.sleep(1.0)
