"""Port allocation for renderer sessions."""

import socket
from typing import List


def reserve_ports(count: int) -> List[int]:
    """Return `count` currently free TCP ports.

    Each port is bound before being returned so that a burst of allocations
    does not hand out the same port twice. The sockets are closed before the
    caller spawns a renderer; the window between close and bind is small and
    is the same trade-off made by the previous sidecar implementation.
    """

    if count <= 0:
        return []
    sockets = []
    ports = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", 0))
            ports.append(sock.getsockname()[1])
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    return ports
