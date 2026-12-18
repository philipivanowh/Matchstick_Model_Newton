"""A small link that sends numpy arrays between two programs over TCP.

live_scene.py (the simulation, in Docker) sends; live_view.py (Polyscope, on
your Mac) receives. Each message is a dict of numpy arrays packed with np.savez,
with its length in front so the receiver knows where it ends. Only numpy and the
standard library are used, so the Mac side needs neither Newton nor Warp.
"""

import io
import socket
import struct
import time

import numpy as np

PORT = 8080  # run.sh publishes this port when the script is given --viewer


def send(sock, **arrays):
    """Send one message: the arrays packed into an .npz, preceded by its byte length."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    sock.sendall(struct.pack("!Q", len(data)) + data)  # !Q = 8-byte unsigned int, network byte order


def _recv_exact(sock, n):
    """Read exactly n bytes; TCP may hand them over in pieces."""
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def recv(sock):
    """Receive one message as {name: array}. Pickled objects are refused, arrays only."""
    (n,) = struct.unpack("!Q", _recv_exact(sock, 8))
    with np.load(io.BytesIO(_recv_exact(sock, n)), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def wait_for_viewer(port=PORT):
    """Simulation side: listen on the port and return the connection once a viewer joins."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))  # every interface: Docker forwards the Mac's port to this one
    server.listen(1)
    print(f"waiting for the Polyscope viewer on port {port} (run live_view.py on your Mac)", flush=True)
    sock, _ = server.accept()
    server.close()
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # send small frames at once, don't batch
    return sock


def connect(host="localhost", port=PORT, timeout=300.0):
    """Viewer side: connect and receive the first message (the scene), retrying until
    the simulation is ready. Returns (socket, scene)."""
    deadline = time.time() + timeout
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.settimeout(None)  # from now on, wait as long as it takes
            return sock, recv(sock)
        except OSError:  # nobody listening yet; Docker's port forward may also accept, then drop
            if time.time() > deadline:
                raise
            time.sleep(1.0)
