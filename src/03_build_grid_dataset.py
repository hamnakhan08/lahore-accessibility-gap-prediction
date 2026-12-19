"""Step 3 - Combine raw OSM JSON + WorldPop raster into one raw table (1 row = 1 grid cell of 500 m).

Output: data/raw/grid_raw.csv  (still un-cleaned: may contain NaNs, nodata, odd values)
Run:    python src/03_build_grid_dataset.py
"""
import glob, gzip, json
from collections import Counter
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Polygon, LineString, Point, box
from scipy.spatial import cKDTree
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from config import *

to_utm = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)


def read_elements(layer):
    seen, out = set(), []
    for fn in sorted(glob.glob(str(OSM_DIR / f"{layer}_*.json.gz"))):
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for el in json.load(f).get("elements", []):
                key = (el["type"], el["id"])
                if key not in seen:          # ways crossing tile borders appear twice
                    seen.add(key)
                    out.append(el)
    print(f"{layer}: {len(out)} unique elements")
    return out


def utm_coords(geometry):
    lon = [p["lon"] for p in geometry]; lat = [p["lat"] for p in geometry]
    x, y = to_utm.transform(lon, lat)
    return list(zip(x, y))


def make_grid():
    s, w, n, e = BBOX
    x0, y0 = to_utm.transform(w, s); x1, y1 = to_utm.transform(e, n)
    xs = np.arange(x0, x1, CELL_SIZE_M); ys = np.arange(y0, y1, CELL_SIZE_M)
    recs = [(f"r{r}_c{c}", r, c, x, y) for r, y in enumerate(ys) for c, x in enumerate(xs)]
    df = pd.DataFrame(recs, columns=["cell_id", "row", "col", "minx", "miny"])
    df["geometry"] = [box(x, y, x + CELL_SIZE_M, y + CELL_SIZE_M) for x, y in zip(df.minx, df.miny)]
    g = gpd.GeoDataFrame(df, geometry="geometry", crs=UTM_CRS)
    cen = g.geometry.centroid
    lon, lat = Transformer.from_crs(UTM_CRS, WGS84, always_xy=True).transform(cen.x.values, cen.y.values)
    g["lon"], g["lat"] = lon, lat
    g["cen_x"], g["cen_y"] = cen.x.values, cen.y.values
    print("grid cells:", len(g))
    return g


def cell_index(x, y, grid_minx, grid_miny, ncols):
    c = np.floor((x - grid_minx) / CELL_SIZE_M).astype(int)
    r = np.floor((y - grid_miny) / CELL_SIZE_M).astype(int)
    return r, c


def main():
    grid = make_grid()
    gminx, gminy = grid.minx.min(), grid.miny.min()
    nrows, ncols = grid.row.max() + 1, grid.col.max() + 1
    key = grid.row.values * ncols + grid.col.values           # cell key = row*ncols+col
    pos = pd.Series(np.arange(len(grid)), index=key)

    def add(col, keys, vals, fill=0.0):
        s = pd.Series(vals, index=keys).groupby(level=0).sum()
        grid[col] = fill
        idx = pos.reindex(s.index)
        ok = idx.notna().values
        grid.loc[grid.index[idx[ok].astype(int).values], col] = s.values[ok]

    # ---------- buildings (counted by centroid) ----------
    cents, areas = [], []
    for el in read_elements("buildings"):
        g = el.get("geometry", [])
        if len(g) >= 4:
            poly = Polygon(utm_coords(g))
            if poly.is_valid and poly.area > 0:
                cents.append((poly.centroid.x, poly.centroid.y)); areas.append(poly.area)
    cents = np.array(cents)
    r, c = cell_index(cents[:, 0], cents[:, 1], gminx, gminy, ncols)
    ok = (r >= 0) & (c >= 0) & (r < nrows) & (c < ncols)
    keys = r[ok] * ncols + c[ok]
    add("building_count", keys, np.ones(ok.sum()))
    add("building_area_m2", keys, np.array(areas)[ok])

    # ---------- roads (length per cell, junctions) ----------
    lines, deg = [], Counter()
    for el in read_elements("roads"):
        g = el.get("geometry", [])
        if len(g) >= 2:
            lines.append(LineString(utm_coords(g)))
            pts = [(round(p["lon"], 7), round(p["lat"], 7)) for p in g]
            for i, p in enumerate(pts):
                deg[p] += 1 if i in (0, len(pts) - 1) else 2   # incident segments at the node
    roads = gpd.GeoDataFrame(geometry=lines, crs=UTM_CRS)
    clipped = gpd.overlay(roads, grid[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
    ln = clipped.groupby("cell_id").geometry.apply(lambda s: s.length.sum())
    grid["road_length_m"] = grid.cell_id.map(ln).fillna(0.0)
    for name, cond in (("intersection_count", lambda d: d >= 3), ("dead_end_count", lambda d: d == 1)):
        pts = np.array([p for p, d in deg.items() if cond(d)])
        if len(pts):
            x, y = to_utm.transform(pts[:, 0], pts[:, 1])
            r, c = cell_index(np.array(x), np.array(y), gminx, gminy, ncols)
            ok = (r >= 0) & (c >= 0) & (r < nrows) & (c < ncols)
            add(name, r[ok] * ncols + c[ok], np.ones(ok.sum()))
        else:
            grid[name] = 0.0

    # ---------- land use (area per group inside each cell) ----------
    rows = []
    for el in read_elements("landuse"):
        g = el.get("geometry", []); grp = LANDUSE_GROUPS.get(el.get("tags", {}).get("landuse"), "other")
        if len(g) >= 4:
            poly = Polygon(utm_coords(g))
            if poly.is_valid:
                rows.append((grp, poly))
    lu = gpd.GeoDataFrame({"grp": [a for a, _ in rows]}, geometry=[b for _, b in rows], crs=UTM_CRS)
    lu_clip = gpd.overlay(lu, grid[["cell_id", "geometry"]], how="intersection", keep_geom_type=True)
    lu_clip["area"] = lu_clip.geometry.area
    piv = lu_clip.pivot_table(index="cell_id", columns="grp", values="area", aggfunc="sum")
    for grp in ["residential", "commercial", "industrial", "agri", "greenery", "other"]:
        grid[f"landuse_{grp}_m2"] = grid.cell_id.map(piv[grp]).fillna(0.0) if grp in piv else 0.0

    # ---------- facilities (used ONLY to build the target) ----------
    fac = {"school": [], "hospital": [], "clinic": [], "park": []}
    for el in read_elements("facilities"):
        t = el.get("tags", {})
        lat = el.get("lat") or el.get("center", {}).get("lat"); lon = el.get("lon") or el.get("center", {}).get("lon")
        if lat is None:
            continue
        kind = (("school" if t.get("amenity") == "school" else None)
                or ("hospital" if t.get("amenity") == "hospital" else None)
                or ("clinic" if (t.get("amenity") in ("clinic", "doctors") or t.get("healthcare") == "clinic") else None)
                or ("park" if t.get("leisure") in ("park", "garden") else None))
        if kind:
            fac[kind].append(to_utm.transform(lon, lat))
    for kind, pts in fac.items():
        pts = np.array(pts)
        print(f"facilities {kind}: {len(pts)}")
        if len(pts) == 0:
            grid[f"fac_count_{kind}"], grid[f"dist_{kind}_m"] = 0, np.nan
            continue
        r, c = cell_index(pts[:, 0], pts[:, 1], gminx, gminy, ncols)
        ok = (r >= 0) & (c >= 0) & (r < nrows) & (c < ncols)
        add(f"fac_count_{kind}", r[ok] * ncols + c[ok], np.ones(ok.sum()))
        d, _ = cKDTree(pts).query(grid[["cen_x", "cen_y"]].values)
        grid[f"dist_{kind}_m"] = d

    # ---------- WorldPop population (sum of 100 m pixels inside each cell) ----------
    with rasterio.open(WORLDPOP_FILE) as src:
        s, w, n, e = BBOX
        win = from_bounds(w, s, e, n, transform=src.transform)
        arr = src.read(1, window=win).astype("float64")
        tr = src.window_transform(win)
        nodata = src.nodata
    rr, cc = np.meshgrid(np.arange(arr.shape[0]), np.arange(arr.shape[1]), indexing="ij")
    lon, lat = tr * (cc.ravel() + 0.5, rr.ravel() + 0.5)
    x, y = to_utm.transform(lon, lat)
    r, c = cell_index(np.array(x), np.array(y), gminx, gminy, ncols)
    v = arr.ravel()
    valid = (~np.isnan(v)) & (v != nodata if nodata is not None else True) & (r >= 0) & (c >= 0) & (r < nrows) & (c < ncols)
    k = r[valid] * ncols + c[valid]
    pop = pd.Series(v[valid]).groupby(k).sum()
    cnt = pd.Series(1, index=k).groupby(level=0).sum()
    grid["pop_total"] = np.nan; grid["pop_pixels"] = 0
    idx = pos.reindex(pop.index); ok = idx.notna().values
    grid.loc[grid.index[idx[ok].astype(int).values], "pop_total"] = pop.values[ok]
    grid.loc[grid.index[idx[ok].astype(int).values], "pop_pixels"] = cnt.reindex(pop.index).values[ok]

    out = grid.drop(columns=["geometry", "cen_x", "cen_y"])
    # keep the grid only where we have any signal at all (drops empty rural/desert cells before cleaning)
    out = out[(out.building_count > 0) | (out.road_length_m > 0) | (out.pop_total.fillna(0) > 0)]
    out.to_csv(RAW_DIR / "grid_raw.csv", index=False)
    print("saved", RAW_DIR / "grid_raw.csv", out.shape)


if __name__ == "__main__":
    main()
