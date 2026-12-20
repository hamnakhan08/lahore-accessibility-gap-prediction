"""Step 3 - Combine the scraped OSM files (buildings + facilities) with the WorldPop raster.
1 row = 1 grid cell. Output: data/raw/grid_raw.csv  (still un-cleaned)

This version uses ONLY the layers that were actually collected: buildings, facilities, population
(roads and land use could not be collected because the Overpass servers were overloaded).
Run:  python src/03_build_grid_dataset.py
"""
import glob, gzip, json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Polygon, box
from scipy.spatial import cKDTree
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer

# ---------------- settings (edit here) ----------------
STUDY_BBOX = (31.30, 74.10, 31.68, 74.55)    # south, west, north, east: whole scraped area (all 16 building tiles must exist)
CELL_SIZE_M = 500                            # grid resolution. If you get < 2,500 records, try 400 or 300
SMALL_BLD_M2, LARGE_BLD_M2 = 50, 200         # thresholds for small / large buildings
SCRAPE_BBOX, SCRAPE_TILES = (31.30, 74.10, 31.68, 74.55), 4   # the box + tiling used by the scraper (names t<row><col>)
UTM, WGS = "EPSG:32643", "EPSG:4326"
# -------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OSM_DIR, RAW_DIR = ROOT / "data" / "raw" / "osm", ROOT / "data" / "raw"
to_utm = Transformer.from_crs(WGS, UTM, always_xy=True)


def read_elements(layer):
    seen, out = set(), []
    files = sorted(glob.glob(str(OSM_DIR / f"{layer}_*.json.gz")))
    for fn in files:
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for el in json.load(f).get("elements", []):
                key = (el.get("type"), el.get("id"))
                if key not in seen:
                    seen.add(key); out.append(el)
    print(f"{layer}: {len(files)} files, {len(out)} unique elements")
    return out


def missing_building_tiles():
    """Tiles (row, col) of the scraper's grid that cover the study area but have no buildings file."""
    s, w, n, e = SCRAPE_BBOX; dl, dn = (n - s) / SCRAPE_TILES, (e - w) / SCRAPE_TILES
    missing = set()
    for i in range(SCRAPE_TILES):
        for j in range(SCRAPE_TILES):
            lat0, lat1, lon0, lon1 = s + i * dl, s + (i + 1) * dl, w + j * dn, w + (j + 1) * dn
            overlaps = lat0 < STUDY_BBOX[2] and lat1 > STUDY_BBOX[0] and lon0 < STUDY_BBOX[3] and lon1 > STUDY_BBOX[1]
            if overlaps and not (OSM_DIR / f"buildings_t{i}{j}.json.gz").exists():
                missing.add((i, j))
    return missing


def to_xy(el):
    """Return (x, y, area_m2) in UTM metres for a building element, whatever format the scraper saved."""
    g = el.get("geometry")
    if g and len(g) >= 4:
        lon = [p["lon"] for p in g]; lat = [p["lat"] for p in g]
        x, y = to_utm.transform(lon, lat)
        poly = Polygon(zip(x, y))
        if poly.is_valid and poly.area > 0:
            return poly.centroid.x, poly.centroid.y, poly.area
        return None
    if "bounds" in el:
        b = el["bounds"]
        x0, y0 = to_utm.transform(b["minlon"], b["minlat"]); x1, y1 = to_utm.transform(b["maxlon"], b["maxlat"])
        return (x0 + x1) / 2, (y0 + y1) / 2, abs((x1 - x0) * (y1 - y0))
    c = el.get("center") or ({"lat": el["lat"], "lon": el["lon"]} if "lat" in el else None)
    if c:
        x, y = to_utm.transform(c["lon"], c["lat"]); return x, y, np.nan      # count only, no area
    return None


def main():
    s, w, n, e = STUDY_BBOX
    x0, y0 = to_utm.transform(w, s); x1, y1 = to_utm.transform(e, n)
    xs, ys = np.arange(x0, x1, CELL_SIZE_M), np.arange(y0, y1, CELL_SIZE_M)
    ncols = len(xs)
    grid = pd.DataFrame([(r, c, x, y) for r, y in enumerate(ys) for c, x in enumerate(xs)], columns=["row", "col", "minx", "miny"])
    grid["cell_id"] = "r" + grid.row.astype(str) + "_c" + grid.col.astype(str)
    grid["cen_x"], grid["cen_y"] = grid.minx + CELL_SIZE_M / 2, grid.miny + CELL_SIZE_M / 2
    grid["lon"], grid["lat"] = Transformer.from_crs(UTM, WGS, always_xy=True).transform(grid.cen_x.values, grid.cen_y.values)
    grid["cell_size_m"] = CELL_SIZE_M
    print("grid cells:", len(grid), f"({len(ys)} x {ncols}) of {CELL_SIZE_M} m")
    # cells that lie in a tile whose building file is missing would look empty -> leave them out
    miss = missing_building_tiles()
    if miss:
        s0, w0, n0, e0 = SCRAPE_BBOX; dl, dn = (n0 - s0) / SCRAPE_TILES, (e0 - w0) / SCRAPE_TILES
        ti = np.clip(np.floor((grid.lat - s0) / dl).astype(int), 0, SCRAPE_TILES - 1)
        tj = np.clip(np.floor((grid.lon - w0) / dn).astype(int), 0, SCRAPE_TILES - 1)
        bad = pd.Series(list(zip(ti, tj)), index=grid.index).isin(miss)
        print("WARNING: no building file for tiles", sorted(f"t{i}{j}" for i, j in miss),
              f"-> {int(bad.sum())} cells in these tiles are excluded")
        grid = grid[~bad].reset_index(drop=True)
    else:
        print("building tiles: all tiles covering the study area are present")
    key = (grid.row * ncols + grid.col).values
    gx0, gy0 = xs[0], ys[0]

    def keys_of(x, y):
        c = np.floor((x - gx0) / CELL_SIZE_M).astype(int); r = np.floor((y - gy0) / CELL_SIZE_M).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < len(ys)) & (c < ncols)
        return r * ncols + c, ok

    # ---------- buildings ----------
    rows = [t for t in (to_xy(el) for el in read_elements("buildings")) if t]
    b = np.array(rows, dtype="float64")
    k, ok = keys_of(b[:, 0], b[:, 1])
    bd = pd.DataFrame({"key": k[ok], "area": b[ok, 2]})
    g = bd.groupby("key")
    stats = pd.DataFrame({
        "building_count": g.size(),
        "building_area_m2": g.area.sum(min_count=1),
        "bld_area_median_m2": g.area.median(),
        "bld_small_count": g.area.apply(lambda a: int((a < SMALL_BLD_M2).sum())),
        "bld_large_count": g.area.apply(lambda a: int((a >= LARGE_BLD_M2).sum())),
        "n_area_known": g.area.count()})
    grid = grid.merge(stats, left_on=pd.Series(key, index=grid.index), right_index=True, how="left")
    print(f"buildings placed in cells: {int(ok.sum())} (area known for {int(bd.area.notna().sum())})")

    # ---------- facilities (used ONLY to build the target) ----------
    fac = {"school": [], "hospital": [], "clinic": [], "park": []}
    for el in read_elements("facilities"):
        t = el.get("tags", {})
        lat = el.get("lat") if el.get("lat") is not None else (el.get("center") or {}).get("lat")
        lon = el.get("lon") if el.get("lon") is not None else (el.get("center") or {}).get("lon")
        if lat is None:
            continue
        a, h, l = t.get("amenity"), t.get("healthcare"), t.get("leisure")
        kind = ("school" if a == "school" else "hospital" if a == "hospital"
                else "clinic" if (a in ("clinic", "doctors") or h == "clinic") else "park" if l in ("park", "garden") else None)
        if kind:
            fac[kind].append(to_utm.transform(lon, lat))
    for kind, pts in fac.items():
        pts = np.array(pts); print(f"facilities {kind}: {len(pts)}")
        if len(pts) == 0:
            grid[f"fac_count_{kind}"], grid[f"dist_{kind}_m"] = 0, np.nan; continue
        kk, ok = keys_of(pts[:, 0], pts[:, 1])
        cnt = pd.Series(1, index=kk[ok]).groupby(level=0).sum()
        grid[f"fac_count_{kind}"] = pd.Series(key, index=grid.index).map(cnt).fillna(0).astype(int)
        grid[f"dist_{kind}_m"] = cKDTree(pts).query(grid[["cen_x", "cen_y"]].values)[0]

    # ---------- WorldPop ----------
    tif = sorted(glob.glob(str(RAW_DIR / "worldpop" / "*.tif")))
    if not tif:
        raise SystemExit("No raster found in data/raw/worldpop/ - run src/02_download_worldpop.py")
    with rasterio.open(tif[0]) as src:
        win = from_bounds(w, s, e, n, transform=src.transform)
        arr = src.read(1, window=win).astype("float64"); tr = src.window_transform(win); nodata = src.nodata
    rr, cc = np.meshgrid(np.arange(arr.shape[0]), np.arange(arr.shape[1]), indexing="ij")
    lon, lat = tr * (cc.ravel() + 0.5, rr.ravel() + 0.5)
    x, y = to_utm.transform(lon, lat)
    kk, ok = keys_of(np.array(x), np.array(y)); v = arr.ravel()
    valid = ok & ~np.isnan(v) & ((v != nodata) if nodata is not None else True) & (v >= 0)
    pop = pd.Series(v[valid]).groupby(kk[valid]).sum(); cnt = pd.Series(1, index=kk[valid]).groupby(level=0).sum()
    grid["pop_total"] = pd.Series(key, index=grid.index).map(pop)          # NaN where the raster has no data
    grid["pop_pixels"] = pd.Series(key, index=grid.index).map(cnt).fillna(0).astype(int)
    print("raster:", Path(tif[0]).name, "| cells with population estimate:", int(grid.pop_total.notna().sum()))

    out = grid.drop(columns=["cen_x", "cen_y"])
    out = out[(out.building_count.fillna(0) > 0) | (out.pop_total.fillna(0) > 0)]
    out.to_csv(RAW_DIR / "grid_raw.csv", index=False)
    print("saved", RAW_DIR / "grid_raw.csv", out.shape)


if __name__ == "__main__":
    main()
