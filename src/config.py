"""Shared settings for the Lahore accessibility-gap project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OSM_DIR = RAW_DIR / "osm"
WORLDPOP_DIR = RAW_DIR / "worldpop"
CLEAN_DIR = ROOT / "data" / "clean"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Bounding box around Lahore (south, west, north, east) in WGS84 lat/lon.
# Larger than the built-up city so that >= 2,500 populated cells remain after filtering.
BBOX = (31.30, 74.10, 31.68, 74.55)
TILES = 4                      # bbox is split into TILES x TILES requests (keeps Overpass happy)

CELL_SIZE_M = 500              # grid resolution
UTM_CRS = "EPSG:32643"         # UTM zone 43N (metres) - covers Lahore
WGS84 = "EPSG:4326"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "CS4135-Lahore-Accessibility-Gap-Project (student project; contact: hamnakhan08 on GitHub)"
REQUEST_PAUSE_S = 15           # polite pause between Overpass requests

# WorldPop 2020 population count, Pakistan (100 m). Check the exact file on https://www.worldpop.org/
WORLDPOP_URLS = [
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/PAK/pak_ppp_2020_constrained.tif",
    "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/PAK/pak_ppp_2020.tif",
]
WORLDPOP_FILE = WORLDPOP_DIR / "pak_ppp_2020.tif"

ROAD_TYPES = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|"
              "living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")

# landuse tag -> feature group (parks/leisure deliberately NOT used: they are facilities -> leakage)
LANDUSE_GROUPS = {
    "residential": "residential", "commercial": "commercial", "retail": "commercial",
    "industrial": "industrial", "farmland": "agri", "farmyard": "agri", "orchard": "agri",
    "meadow": "greenery", "grass": "greenery", "forest": "greenery", "greenfield": "greenery",
}
