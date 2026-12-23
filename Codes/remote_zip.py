"""Read single files out of a large zip on a web server that supports HTTP range requests (e.g. Zenodo),
without downloading the whole archive. Used by rw_collect.py."""
import io
import zipfile

import requests

# This network's IPv6 route hangs (connections stall in SYN_SENT); curl falls back to IPv4 but Python does not.
import socket as _socket
import urllib3.util.connection as _u3c
_u3c.allowed_gai_family = lambda: _socket.AF_INET

UA = {"User-Agent": "urban-agri-care-eval/1.0 (research test set)"}


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.session = url, 0, requests.Session()
        r = self.session.get(url, headers={**UA, "Range": "bytes=0-0"}, timeout=60, allow_redirects=True)
        self.url = r.url
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for _ in range(4):
            try:
                r = self.session.get(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"}, timeout=(15, 60))
                r.raise_for_status()
                break
            except requests.RequestException:
                continue
        else:
            raise IOError("range read failed")
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20))
