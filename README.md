# Predicting Public-Facility Accessibility-Gap Risk in Lahore
CS4135 Data Science Technologies · Semester Project (Deliverables 1 & 2; Deliverable 3 = Streamlit app)

Lahore (lat 31.30-31.68, lon 74.10-74.55) is divided into 500 m grid cells. For each cell we combine **OpenStreetMap** (buildings and facilities, collected with the Overpass API) and **WorldPop** (population) and classify the **accessibility-gap risk** as **Low / Moderate / High**.

**public link:** <https://lahore-accessibility-gap-prediction-9dgnuladsnbiqhd7kh28mk.streamlit.app/>

## Repository layout
```
src/
  config.py                  shared settings (bounding box, tiling, URLs)
  01_scrape_osm.py           Overpass API -> data/raw/osm/*.json.gz   (raw scraped data: buildings, facilities)
  02_download_worldpop.py    WorldPop raster -> data/raw/worldpop/
  03_build_grid_dataset.py   OSM + WorldPop -> data/raw/grid_raw.csv  (1 row = 1 grid cell)
notebooks/
  01_data_cleaning.ipynb     cleaning + feature engineering + target -> data/clean/
  02_eda.ipynb               EDA, outliers (IQR / Z-score), Matplotlib/Seaborn + Plotly
  03_model_training_tuning.ipynb   feature selection, 4 models, tuning, evaluation (Deliverable 2)
data/raw/  data/clean/       raw and clean datasets
models/                      final_model.joblib + model_info.json
reports/                     tuning_comparison.csv/.md, cleaning_log.csv, figures/
```

## How to run
```bash
git clone https://github.com/hamnakhan08/lahore-accessibility-gap-prediction.git
cd lahore-accessibility-gap-prediction
python -m venv .venv && .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/01_scrape_osm.py            # Overpass API (resumable; finished tiles are skipped)
python src/02_download_worldpop.py     # WorldPop raster (large download)
python src/03_build_grid_dataset.py    # -> data/raw/grid_raw.csv

jupyter notebook                        # run notebooks 01 -> 02 -> 03 in order
```
The raw Overpass files are already included in `data/raw/osm/`, so steps 1 can be skipped.

## Data sources and licences
* **OpenStreetMap** via Overpass API: buildings and facility locations (schools, hospitals, clinics, parks). (c) OpenStreetMap contributors, ODbL. Requests are tiled, rate-limited and retried with back-off.
* **WorldPop** population counts (Pakistan, 2020, 100 m): CC BY 4.0, cite WorldPop (www.worldpop.org).
No personal data is collected.

## Method in brief
* **Features (13):** population, population density, building count/density, built-up share, building size statistics, share of small/large buildings, people per building, and the mean of the 8 neighbouring cells.
* **Target:** weighted distance to the nearest school / clinic / hospital / park (relative to reference distances) × population percentile, cut at the 50th and 80th percentile into Low / Moderate / High.
* **No leakage:** facility distances/counts and the score are excluded from the model inputs; spatially blocked (~4 km) train/test split and cross-validation.
* **Models:** Logistic Regression, KNN, SVM, Random Forest, tuned with Grid/Randomized search; main metric = macro-F1 (+ High-class recall).

## Limitations
OpenStreetMap may be incomplete (some areas have few mapped buildings); WorldPop values are modelled estimates; the target is our own proximity-based definition, not official ground truth; the model has no road-network or land-use information and no data on facility quality, capacity or travel time.
