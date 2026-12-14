"""Download the public float32 inference files and verify their full SHA-256 digests."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://levandox.com/svd-studio/"
CACHE = Path("weights")
DIGESTS = {
    "flow_free": "3a36be5a677c161f8f83a71cfed0e14ec18ca0a4924d1090d0342550ad2fa007",
    "flow_strict": "49db65d523cbff313f6f8f514272ddbc64607c4ee99bbb1b828f2e67c0d6fa4d",
    "vae_free": "ca298fc5cee253baf0b180679d143ff4fd15f89506e9a9c628fabd09df51ee11",
    "vae_strict": "5b372b9bb2c726543daaafd253d35162421b5f463c12abc3d0c1951051608ad7",
}


def fetch(name):
    digest = DIGESTS[name]
    filename = f"{name}-{digest[:12]}.bin"
    path = CACHE / filename
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    CACHE.mkdir(exist_ok=True)
    print(f"Downloading {filename}", flush=True)
    with urlopen(BASE_URL + filename, timeout=60) as response:
        data = response.read(16 * 1024 * 1024)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {filename}")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)
    return path
