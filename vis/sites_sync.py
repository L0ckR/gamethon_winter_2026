"""Forward the local read-only dashboard to its owner-private Site."""
import gzip
import hashlib
import json
import sys
import time
from urllib.parse import urlparse
import requests

def run(origin, token, write_key):
    if urlparse(origin).scheme != "https":
        raise ValueError("HTTPS Site required")
    base = "http://127.0.0.1:8765/api/"
    session=requests.Session()
    hashes={}
    key_path = __import__("pathlib").Path(__file__).resolve().parents[1]/"docs/api_key"
    private=key_path.read_bytes().strip()
    def push(key, data):
        if private and private in data:
            raise ValueError("Unexpected private value in dashboard response")
        digest=hashlib.sha256(data).digest()
        if hashes.get(key)==digest:
            return
        response=session.put(origin+"/sync/"+key,data=gzip.compress(data,compresslevel=2,mtime=0),
            headers={"OAI-Sites-Authorization":"Bearer "+token,"X-GT-Format":"json-gzip","X-GT-Write-Key":write_key},
            timeout=10,allow_redirects=False)
        if response.status_code!=204:
            raise RuntimeError(f"sync {key}: HTTP {response.status_code}")
        hashes[key]=digest
    def read(key,params=None):
        response=session.get(base+key,params=params,timeout=6)
        response.raise_for_status()
        return response.content
    next_status=0
    last_map=None
    while True:
        try:
            push("server_live",read("server_live"))
            bc=read("bc_live"); state=json.loads(bc)
            stamp=(state.get("match"),state.get("map_file"),state.get("turn") if not state.get("map") else None)
            if stamp!=last_map and state.get("map_file"):
                push("replay",read("replay",{"file":state["map_file"]}));last_map=stamp
            push("bc_live",bc)
            if time.monotonic()>=next_status:
                push("status",read("status"))
                next_status=time.monotonic()+8
        except (requests.RequestException,ValueError,RuntimeError) as exc:
            print("Dashboard sync:",type(exc).__name__,str(exc)[:180],flush=True)
            time.sleep(3)
        time.sleep(2)

if __name__=="__main__":
    config=json.loads(sys.stdin.readline())
    run(config["origin"].rstrip("/"),config["token"],config["write_key"])
