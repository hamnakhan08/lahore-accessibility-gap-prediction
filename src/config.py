
"""Shared settings for the Lahore accessibility-gap project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OSM_DIR = RAW_DIR / "osm"
WORLDPOP_DIR = RAW_DIR / "worldpop"
CLEAN_DIR = ROOT / "data" / "clean"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Lahore bounding box (south, west, north, east)
BBOX = (31.30, 74.10, 31.68, 74.55)

# Divide Lahore into 4 x 4 tiles
TILES = 4

# Grid settings
CELL_SIZE_M = 500
UTM_CRS = "EPSG:32643"
WGS84 = "EPSG:4326"

# Overpass servers that returned valid JSON in the connectivity test
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

USER_AGENT = "CS4135-Lahore-Accessibility-Gap-Project (student project)"
REQUEST_PAUSE_S = 15

# WorldPop population data
WORLDPOP_URLS = [
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/PAK/pak_ppp_2020_constrained.tif",
    "https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/PAK/pak_ppp_2020.tif",
]

WORLDPOP_FILE = WORLDPOP_DIR / "pak_ppp_2020.tif"

# Road categories
ROAD_TYPES = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|"
    "residential|service|living_street|motorway_link|trunk_link|"
    "primary_link|secondary_link|tertiary_link"
)

# Land-use categories
LANDUSE_GROUPS = {
    "residential": "residential",
    "commercial": "commercial",
    "retail": "commercial",
    "industrial": "industrial",
    "farmland": "agri",
    "farmyard": "agri",
    "orchard": "agri",
    "meadow": "greenery",
    "grass": "greenery",
    "forest": "greenery",
    "greenfield": "greenery",
}
