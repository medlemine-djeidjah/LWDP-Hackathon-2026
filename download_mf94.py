"""Parallel downloader for Météo-France BASE/HOR 94 mainland departments (188 files, ~3.3 GB).
Exact official data.gouv.fr URLs matching team_model/external_data.md.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import urllib.request

BASE_URL = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external_data", "meteofrance_hor")
os.makedirs(OUT_DIR, exist_ok=True)

DEPTS = [f"{d:02d}" for d in range(1, 96) if d != 20]
PERIODS = ["previous-2020-2024", "latest-2025-2026"]
FILES = [f"H_{d}_{p}.csv.gz" for d in DEPTS for p in PERIODS]


def fetch_one(fn: str):
    dst = os.path.join(OUT_DIR, fn)
    tmp = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return fn, os.path.getsize(dst), True
    url = f"{BASE_URL}/{fn}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LWDP-Hackathon/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dst)
            return fn, os.path.getsize(dst), False
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt == 2 or "Name or service not known" in str(e):
                raise RuntimeError(f"Failed {fn}: {e}")
            time.sleep(1.5 * (attempt + 1))


def main():
    t0 = time.time()
    done = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch_one, fn) for fn in FILES]
        for fut in as_completed(futs):
            fn, sz, skipped = fut.result()
            done += 1
            total_bytes += sz
            if done % 25 == 0 or done == len(FILES):
                mb = total_bytes / (1024 * 1024)
                dt = max(time.time() - t0, 0.1)
                print(f"[{done:3d}/{len(FILES)}] {mb:7.1f} MB total ({mb/dt:5.1f} MB/s)", flush=True)
    print(f"DONE: {done}/{len(FILES)} files in {OUT_DIR} ({total_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
