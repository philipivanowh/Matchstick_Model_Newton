"""Exchange dicts of numpy arrays over TCP.

live_scene.py (in Docker) sends the scene and its frames; live_view.py (Polyscope, on the
host) sends back friction changes and resets. Each message is an np.savez payload
prefixed with its length, since TCP has no message boundaries.
"""

import io
import socket
import struct
import time

import numpy as np

PORT = 8080  # published by run.sh when --viewer is passed


def send(sock, **arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    data = buffer.getvalue()
    sock.sendall(struct.pack("!Q", len(data)) + data)  # !Q: 8-byte unsigned length


def recv(sock):
    """Receive one message as {name: array}. Pickled objects are rejected."""
    (length,) = struct.unpack("!Q", _recv_exactly(sock, 8))
    with np.load(io.BytesIO(_recv_exactly(sock, length)), allow_pickle=False) as npz:
        return {name: npz[name] for name in npz.files}


def _recv_exactly(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(min(n - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        data += chunk
    return data


def wait_for_viewer(port=PORT):
    """Simulation side: block until a viewer connects, then return the connection."""
    server = socket.create_server(("0.0.0.0", port))  # all interfaces, for Docker's port forward
    print(f"waiting for the Polyscope viewer on port {port} (run live_view.py on your Mac)", flush=True)
    sock, _ = server.accept()
    server.close()
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # no Nagle delay for small frames
    return sock


def connect(host="localhost", port=PORT, timeout=300.0):
    """Viewer side: connect and receive the scene, retrying until the simulation is up.
    Returns (socket, scene)."""
    give_up = time.time() + timeout
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.settimeout(None)
            return sock, recv(sock)
        except OSError:  # not up yet; Docker's port forward may accept and then drop
            if time.time() > give_up:
                raise
            time.sleep(1.0)
