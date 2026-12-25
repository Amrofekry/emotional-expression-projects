"""Download files kept in Git LFS without needing git-lfs, checking every SHA-256."""
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

POINTER = re.compile(r"oid sha256:([0-9a-f]{64})\s+size (\d+)")
JSON = "application/vnd.git-lfs+json"


def clone(url, folder):
    """Small clone: text files plus one-line pointers in place of the large files."""
    folder = Path(folder)
    if not (folder / ".git").exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c",
                        "filter.lfs.required=false", "clone", "-q", "--depth", "1", url, str(folder)], check=True)
    return folder


def pointer(path):
    """(sha256, size) if the file is still an LFS pointer, else None."""
    path = Path(path)
    if path.stat().st_size > 1000:
        return None
    m = POINTER.search(path.read_text(errors="ignore"))
    return (m[1], int(m[2])) if m else None


def _open(request, tries=6):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def links(repo_url, objects):
    """Ask the server where each (sha256, size) can be downloaded."""
    found = {}
    for i in range(0, len(objects), 100):
        body = {"operation": "download", "transfers": ["basic"],
                "objects": [{"oid": o, "size": s} for o, s in objects[i:i + 100]]}
        req = urllib.request.Request(f"{repo_url}/info/lfs/objects/batch", json.dumps(body).encode(),
                                     {"Accept": JSON, "Content-Type": JSON})
        with _open(req) as r:
            for o in json.load(r)["objects"]:
                if "actions" in o:
                    found[o["oid"]] = (o["actions"]["download"]["href"], o["actions"]["download"].get("header") or {})
    return found


def fetch(href, header, sha256, out):
    out = Path(out)
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        digest = hashlib.sha256()
        with _open(urllib.request.Request(href, headers=header)) as r, open(part, "wb") as f:
            while block := r.read(1 << 20):
                digest.update(block)
                f.write(block)
        if digest.hexdigest() == sha256:
            part.replace(out)
            return out
    part.unlink(missing_ok=True)
    raise IOError(f"Checksum never matched for {out.name}")


def fetch_all(repo_url, jobs, workers=8, done=None):
    """jobs: {output path: (sha256, size)}. Finished files are skipped, so it can be resumed."""
    todo = {p: v for p, v in jobs.items() if not Path(p).exists() or Path(p).stat().st_size != v[1]}
    print(f"{len(jobs) - len(todo)} files already here, {len(todo)} to download "
          f"({sum(s for _, s in todo.values()) / 1e9:.2f} GB)", flush=True)
    failed, where = [], links(repo_url, list({v for v in todo.values()}))
    with ThreadPoolExecutor(workers) as pool:
        futures = {}
        for p, (sha, _) in todo.items():
            if sha in where:
                futures[pool.submit(fetch, *where[sha], sha, p)] = p
            else:
                failed.append((str(p), "not on the server"))
        for i, f in enumerate(as_completed(futures), 1):
            try:
                path = f.result()
                if done:
                    done(path)
            except Exception as e:  # keep going; every failure is listed at the end
                failed.append((str(futures[f]), repr(e)))
            if i % 500 == 0 or i == len(futures):
                print(f"{i}/{len(futures)}", flush=True)
    return failed
