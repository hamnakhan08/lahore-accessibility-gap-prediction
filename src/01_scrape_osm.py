"""Step 1 - Scrape raw OpenStreetMap data for Lahore.

Data is collected through the Overpass API.
Raw data is saved as compressed JSON files.
The script can be resumed if interrupted.
"""

import gzip
import json
import sys
import time

import requests

from config import (
    BBOX,
    TILES,
    OSM_DIR,
    OVERPASS_URLS,
    USER_AGENT,
    REQUEST_PAUSE_S,
    ROAD_TYPES,
)

HEADERS = {"User-Agent": USER_AGENT}


def tile_boxes():
    """Divide Lahore bounding box into smaller tiles."""

    s, w, n, e = BBOX

    dlat = (n - s) / TILES
    dlon = (e - w) / TILES

    for i in range(TILES):
        for j in range(TILES):

            yield (
                i,
                j,
                (
                    s + i * dlat,
                    w + j * dlon,
                    s + (i + 1) * dlat,
                    w + (j + 1) * dlon,
                ),
            )


def query_for(layer, b):
    """Create an Overpass query for each data layer."""

    bb = (
        f"({b[0]:.6f},{b[1]:.6f},"
        f"{b[2]:.6f},{b[3]:.6f})"
    )

    head = "[out:json][timeout:300][maxsize:1073741824];"

    if layer == "buildings":
        return head + f'way["building"]{bb};out skel geom qt;'

    if layer == "facilities":
        return (
            head
            + f'(nwr["amenity"~"^(school|hospital|clinic|doctors)$"]{bb};'
            + f'nwr["healthcare"="clinic"]{bb};'
            + f'nwr["leisure"~"^(park|garden)$"]{bb};);'
            + "out center tags qt;"
        )

    raise ValueError(f"Unknown layer: {layer}")


def fetch(query, rounds=4):
    """Try available Overpass servers and validate their responses."""

    for rnd in range(1, rounds + 1):

        for url in OVERPASS_URLS:

            host = url.split("/")[2]

            try:
                response = requests.post(
                    url,
                    data={"data": query},
                    headers=HEADERS,
                    timeout=400,
                )

                if response.status_code == 200:

                    try:
                        payload = response.json()

                        if (
                            isinstance(payload, dict)
                            and isinstance(payload.get("elements"), list)
                        ):
                            return payload

                        print(
                            f"{host}: Invalid Overpass JSON response",
                            flush=True,
                        )

                    except ValueError:
                        print(
                            f"{host}: Response was not JSON",
                            flush=True,
                        )

                else:
                    print(
                        f"{host}: HTTP {response.status_code}",
                        flush=True,
                    )

            except requests.RequestException as error:

                print(
                    f"{host}: Connection error: {error}",
                    flush=True,
                )

            time.sleep(5)

        wait = 45 * rnd

        print(
            f"All servers busy. Waiting {wait} seconds...",
            flush=True,
        )

        time.sleep(wait)

    raise RuntimeError(
        "Overpass request failed repeatedly. "
        "Try again later."
    )


def test_servers():
    """Test whether Overpass servers return valid responses."""

    query = (
        '[out:json][timeout:25];'
        'node["amenity"="school"]'
        '(31.55,74.34,31.56,74.35);'
        "out count;"
    )

    for url in OVERPASS_URLS:

        host = url.split("/")[2]

        try:
            response = requests.post(
                url,
                data={"data": query},
                headers=HEADERS,
                timeout=60,
            )

            print(
                f"{host}: HTTP {response.status_code} | "
                f"{response.headers.get('content-type', '')}"
            )

            try:
                data = response.json()

                if isinstance(data, dict) and "elements" in data:
                    print("Valid Overpass JSON response")

                else:
                    print("Invalid Overpass response")

            except ValueError:
                print("Response is not JSON")

        except requests.RequestException as error:
            print(f"{host}: ERROR {error}")


def save(path, data):
    """Save raw data safely as compressed JSON."""

    temp_path = path.with_suffix(path.suffix + ".tmp")

    try:

        with gzip.open(
            temp_path,
            "wt",
            encoding="utf-8",
        ) as file:

            json.dump(data, file)

        temp_path.replace(path)

    finally:

        if temp_path.exists():
            temp_path.unlink()


def main():

    if "--test" in sys.argv:
        return test_servers()

    OSM_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    jobs = []

    layers = (
        "facilities",
        "buildings",
    )

    for layer in layers:

        for i, j, box in tile_boxes():

            jobs.append(
                (layer, f"t{i}{j}", box)
            )

    for number, (layer, name, box) in enumerate(jobs, 1):

        output_file = OSM_DIR / f"{layer}_{name}.json.gz"

        if output_file.exists():

            print(
                f"[{number}/{len(jobs)}] "
                f"{output_file.name} already exists - skipped"
            )

            continue

        print(
            f"[{number}/{len(jobs)}] "
            f"Downloading {output_file.name}",
            flush=True,
        )

        query = query_for(layer, box)

        data = fetch(query)

        save(output_file, data)

        print(
            f"Saved {len(data.get('elements', []))} elements",
            flush=True,
        )

        time.sleep(REQUEST_PAUSE_S)

    print(
        "Scraping completed. "
        "Attribution: (c) OpenStreetMap contributors, ODbL."
    )


if __name__ == "__main__":
    sys.exit(main())
