"""Helper: polite cached GET via curl. Responses stored as untrusted data in data/cache."""
import hashlib, json, os, subprocess, time, sys
DATA = "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/cache"
UA = "Mozilla/5.0 (compatible; bibliometric-scan/1.0)"
LOG = "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/query_log.tsv"
def get(url, sleep=0.15, retries=4, raw=False):
    h = hashlib.sha1(url.encode()).hexdigest()
    path = os.path.join(DATA, h + (".xml" if raw else ".json"))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        txt = open(path, encoding="utf-8").read()
        return txt if raw else json.loads(txt)
    for k in range(retries):
        r = subprocess.run(["curl", "-s", "-m", "60", "-A", UA, "-w", "\n%{http_code}", url], capture_output=True, text=True)
        body, _, code = r.stdout.rpartition("\n")
        if code == "200":
            try:
                obj = None if raw else json.loads(body)
            except Exception:
                time.sleep(2 + 3 * k); continue
            with open(path, "w", encoding="utf-8") as f: f.write(body)
            with open(LOG, "a") as f: f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{url}\t{h}\n")
            time.sleep(sleep)
            return body if raw else obj
        time.sleep(3 + 5 * k)
    raise RuntimeError(f"failed {code} {url}")
