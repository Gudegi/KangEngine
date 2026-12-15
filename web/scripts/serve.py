"""Serve an existing browser build on the local machine."""

import argparse
import errno
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from package_demo import VIEWER_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--physics", action="store_true")
    args = parser.parse_args()
    build = Path("build/web") / ("physx" if args.physics else "viewer")
    if not all((build / name).exists() for name in VIEWER_FILES):
        target = "build_web_physx" if args.physics else "build_web"
        parser.error(f"Incomplete viewer in {build}. Run make {target} first.")

    handler = partial(SimpleHTTPRequestHandler, directory=str(build))
    host = "127.0.0.1"
    try:
        server = ThreadingHTTPServer((host, args.port), handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        # Let the OS bind a free port atomically when another server is running.
        server = ThreadingHTTPServer((host, 0), handler)
        print(f"Port {args.port} is in use. Using {server.server_port} instead.")

    with server:
        query = "?physics=1" if args.physics else ""
        print(f"Open http://localhost:{server.server_port}/{query}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
