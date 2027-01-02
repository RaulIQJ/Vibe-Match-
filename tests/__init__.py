"""Tests. Run them from the repo root:  python -m unittest

They use made-up songs, temporary folders and a temporary database, so the real vibematch.db is never touched.
Nothing here can reach the internet: any attempt fails loudly.
"""
import atexit
import contextlib
import io
import os
import shutil
import socket
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# Anything that falls back on the default database gets this one instead
_folder = tempfile.mkdtemp(prefix="vibematch-tests-")
atexit.register(shutil.rmtree, _folder, ignore_errors=True)
os.environ["VIBEMATCH_DB"] = os.path.join(_folder, "tests.db")
# Set before the scripts load .env, which doesn't replace values that exist: the real keys never get used
for key in ("SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "LASTFM_API_KEY"):
    os.environ[key] = "fake-key-for-tests"
os.environ["SPOTIPY_REDIRECT_URI"] = "http://127.0.0.1:8888/callback"

LOCAL = ("127.0.0.1", "::1", "localhost", None, "")
_connect, _getaddrinfo = socket.socket.connect, socket.getaddrinfo


def _local_connect(self, address):
    if isinstance(address, tuple) and address[0] not in LOCAL:
        raise RuntimeError(f"Tests are offline, but something tried to reach {address[0]}")
    return _connect(self, address)


def _local_lookup(host, *args, **kwargs):
    if host not in LOCAL:
        raise RuntimeError(f"Tests are offline, but something tried to reach {host}")
    return _getaddrinfo(host, *args, **kwargs)


socket.socket.connect, socket.getaddrinfo = _local_connect, _local_lookup


@contextlib.contextmanager
def printed():
    """Collect what the code prints. `with printed() as out: ...; out()` returns the text."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="utf-8", write_through=True)  # has reconfigure(), which the scripts call
    with contextlib.redirect_stdout(stream):
        yield lambda: (stream, raw.getvalue().decode("utf-8"))[1]  # holding on to `stream` keeps `raw` open
