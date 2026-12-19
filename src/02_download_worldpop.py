"""Step 2 - Download the WorldPop population raster for Pakistan (2020, 100 m).

The file is large (several hundred MB). It is saved to data/raw/worldpop/ and git-ignored.
If a URL fails, open https://www.worldpop.org/ -> Population Counts -> Pakistan 2020, copy the
.tif link and add it to WORLDPOP_URLS in config.py.
Run:  python src/02_download_worldpop.py
"""
import requests
from tqdm import tqdm
from config import WORLDPOP_URLS, WORLDPOP_FILE, WORLDPOP_DIR, USER_AGENT


def main():
    WORLDPOP_DIR.mkdir(parents=True, exist_ok=True)
    if WORLDPOP_FILE.exists():
        print("Raster already downloaded:", WORLDPOP_FILE)
        return
    for url in WORLDPOP_URLS:
        print("Trying", url)
        try:
            with requests.get(url, stream=True, headers={"User-Agent": USER_AGENT}, timeout=120) as r:
                if r.status_code != 200:
                    print("  status", r.status_code)
                    continue
                total = int(r.headers.get("content-length", 0))
                with open(WORLDPOP_FILE, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            print("Saved", WORLDPOP_FILE)
            return
        except requests.RequestException as exc:
            print("  failed:", exc)
            WORLDPOP_FILE.unlink(missing_ok=True)
    raise SystemExit("All URLs failed - download the .tif manually from worldpop.org (see docstring).")


if __name__ == "__main__":
    main()
