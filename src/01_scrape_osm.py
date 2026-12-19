"""Step 1 - Scrape raw OpenStreetMap data for Lahore through the Overpass API.

Saves compressed raw JSON files in data/raw/osm/ (one per layer and tile).
Re-running skips files that already exist, so the script can be resumed.
Run:  python src/01_scrape_osm.py
"""
import gzip, json, sys, time
import requests
from config import BBOX, TILES, OSM_DIR, OVERPASS_URL, USER_AGENT, REQUEST_PAUSE_S, ROAD_TYPES

HEADERS = {"User-Agent": USER_AGENT}


def tile_boxes():
    s, w, n, e = BBOX
    dlat, dlon = (n - s) / TILES, (e - w) / TILES
    for i in range(TILES):
        for j in range(TILES):
            yield i, j, (s + i * dlat, w + j * dlon, s + (i + 1) * dlat, w + (j + 1) * dlon)


def query_for(layer, b):
    bb = f"({b[0]:.6f},{b[1]:.6f},{b[2]:.6f},{b[3]:.6f})"
    head = "[out:json][timeout:300][maxsize:1073741824];"
    if layer == "buildings":
        return head + f'way["building"]{bb};out skel geom qt;'
    if layer == "roads":
        return head + f'way["highway"~"^({ROAD_TYPES})$"]{bb};out geom qt;'
    if layer == "landuse":
        return head + f'way["landuse"]{bb};out geom qt;'
    if layer == "facilities":
        return head + (f'(nwr["amenity"~"^(school|hospital|clinic|doctors)$"]{bb};'
                       f'nwr["healthcare"="clinic"]{bb};'
                       f'nwr["leisure"~"^(park|garden)$"]{bb};);out center tags qt;')
    raise ValueError(layer)


def fetch(query, tries=5):
    for attempt in range(1, tries + 1):
        try:
            r = requests.post(OVERPASS_URL, data={"data": query}, headers=HEADERS, timeout=400)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code} (attempt {attempt}); waiting...", flush=True)
        except requests.RequestException as exc:
            print(f"  error {exc!r} (attempt {attempt}); waiting...", flush=True)
        time.sleep(30 * attempt)       # back off, never hammer the server
    raise RuntimeError("Overpass request failed repeatedly")


def save(path, data):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)


def main():
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("facilities", "all", BBOX)]
    for layer in ("buildings", "roads", "landuse"):
        jobs += [(layer, f"t{i}{j}", b) for i, j, b in tile_boxes()]
    for k, (layer, name, b) in enumerate(jobs, 1):
        out = OSM_DIR / f"{layer}_{name}.json.gz"
        if out.exists():
            print(f"[{k}/{len(jobs)}] {out.name} exists - skipped")
            continue
        print(f"[{k}/{len(jobs)}] downloading {out.name}", flush=True)
        data = fetch(query_for(layer, b))
        save(out, data)
        print(f"  saved {len(data.get('elements', []))} elements", flush=True)
        time.sleep(REQUEST_PAUSE_S)
    print("Done. Attribution: (c) OpenStreetMap contributors, ODbL.")


if __name__ == "__main__":
    sys.exit(main())
