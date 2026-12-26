# 🏙️ Predicting Public-Facility Accessibility-Gap Risk in Lahore

> Which parts of Lahore have many people but few nearby schools, hospitals, clinics or parks?
> This project divides Lahore into 500 m grid cells, combines **OpenStreetMap** and **WorldPop** data, and uses machine learning to classify each cell's **accessibility-gap risk** as **Low / Moderate / High**.

### 🔗 Live demo: <https://lahore-accessibility-gap-prediction-9dgnuladsnbiqhd7kh28mk.streamlit.app/>

*(Free Streamlit apps go to sleep when idle - if you see a "wake up" button, press it and wait about 30 seconds.)*

---

## Table of contents
1. [What the app can do](#what-the-app-can-do)
2. [Key results](#key-results)
3. [Data sources](#data-sources)
4. [Method](#method)
5. [Repository structure](#repository-structure)
6. [Reproduce the project](#reproduce-the-project)
7. [Limitations](#limitations)
8. [Team](#team)
9. [Licences and attribution](#licences-and-attribution)

---

## What the app can do
* **Pick a place in three ways**: click anywhere on the map to drop a pin, search an area name (e.g. *Johar Town*, *DHA Phase 5*), or type latitude/longitude. The map always stays visible, and the app shows the **name of the area** for every selected point.
* **Predict the risk class** (Low / Moderate / High) of the nearest 500 m cell, with class probabilities and a warning when the model is unsure.
* **What-if mode**: enter population, buildings and neighbourhood values by hand and see the predicted risk.
* **Risk map** of all cells (predicted or reference class, filters, held-out test areas only).
* **Main findings** as charts: held-out performance, confusion matrix, risk by distance from the centre, model comparison before/after tuning, feature importance.
* **Data & limitations** page explaining the sources, how the label is defined and when *not* to trust a prediction.
* **Robust input handling**: empty, negative, non-numeric or impossible values show a message instead of crashing; inputs outside the training range are flagged as extrapolation; missing files give a friendly error.

## Key results

| Item | Value |
|---|---|
| Study area | Lahore, lat 31.30-31.68, lon 74.10-74.55 |
| Records | **4,626** populated grid cells (500 m x 500 m) |
| Features collected | **13** (6 remain after feature selection) |
| Classes | Low ≈ 50 % · Moderate ≈ 30 % · High ≈ 20 % (imbalanced by design) |
| Final model | **Random Forest** (tuned) |
| Cross-validated macro-F1 | 0.64 (spatial 5-fold CV) |
| **Held-out macro-F1** | **0.70** on areas never seen in training |
| Recall of the High class | 0.79 |

Model comparison (macro-F1, default → tuned, on held-out areas):

| Model | Before tuning | After tuning |
|---|---|---|
| Logistic Regression | 0.577 | 0.580 |
| KNN | 0.641 | 0.666 |
| SVM (RBF) | 0.694 | 0.690 |
| **Random Forest** | 0.658 | **0.700** |

Full tables: [`reports/tuning_comparison.md`](reports/tuning_comparison.md). Figures: [`reports/figures/`](reports/figures/).

**Honest findings**
* Population is the strongest signal: without any population feature the held-out macro-F1 falls from 0.70 to 0.48 (the label itself uses population, so some overlap is by design).
* About **74 % of cells have no mapped building** in OpenStreetMap, so building features are often empty.

## Data sources
| Source | What we used | How collected | Licence |
|---|---|---|---|
| **OpenStreetMap** | building footprints; locations of schools, hospitals, clinics and parks | Overpass API, tiled, rate-limited and resumable (`src/01_scrape_osm.py`) | © OpenStreetMap contributors, ODbL |
| **WorldPop** | estimated population, Pakistan 2020, 100 m | raster download (`src/02_download_worldpop.py`), summed into 500 m cells | CC BY 4.0 |
| **Nominatim** (app only) | area-name search and reverse lookup | live requests, ≤ 1 per second, cached | © OpenStreetMap contributors, ODbL |

No personal data is collected, stored or shown.

## Method
```
Overpass API (buildings, facilities) ─┐
                                      ├─► 500 m grid (src/03) ─► cleaning + features + label (notebook 01)
WorldPop raster (population) ─────────┘                                   │
                                                                          ▼
              Streamlit app ◄── final_model.joblib ◄── model training and tuning (notebook 03) ◄── EDA (notebook 02)
```
1. **Grid:** Lahore is split into 500 m cells; each cell is one record.
2. **Features (inputs):** population, population density, building count/density, built-up share, building-size statistics, share of small/large buildings, people per building, and the mean of the 8 neighbouring cells.
3. **Label (target), defined by us:** distance to the nearest mapped school, clinic, hospital and park, compared with reference distances (1 km, 1.5 km, 5 km, 1 km), combined with weights (0.30 / 0.25 / 0.25 / 0.20) and multiplied by the cell's population percentile. The score is cut at its 50th and 80th percentile into Low / Moderate / High. *The reference distances and weights are our assumptions, not official standards.*
4. **No data leakage:** facility distances/counts and the score are never model inputs.
5. **Validation:** spatially blocked (~4 km blocks) train/test split and cross-validation, because neighbouring cells look alike. The metric is **macro-F1** (fair for imbalanced classes) plus the recall of the High class.
6. **Models:** Logistic Regression, KNN, SVM and Random Forest, compared before and after Grid/Randomized search; two alternatives were compared for scaling, skew handling and class weighting.

## Repository structure
```
.
├── app/                         Deliverable 3 - web application
│   ├── streamlit_app.py         frontend (Streamlit)
│   ├── backend.py               Python backend: loading, input validation, prediction, place search
│   └── requirements.txt         lightweight dependencies for deployment
├── tests/                       smoke tests for the app (python tests/test_app.py)
├── src/                         Deliverable 1 - data collection
│   ├── config.py                shared settings
│   ├── 01_scrape_osm.py         Overpass API scraper (buildings, facilities)
│   ├── 02_download_worldpop.py  population raster download
│   └── 03_build_grid_dataset.py OSM + WorldPop -> grid table
├── notebooks/
│   ├── 01_data_cleaning.ipynb   cleaning, feature engineering, label construction
│   ├── 02_eda.ipynb             exploratory analysis (IQR/Z-score outliers, Matplotlib/Seaborn, Plotly)
│   └── 03_model_training_tuning.ipynb   Deliverable 2 - models, tuning, evaluation, limitations
├── data/
│   ├── raw/                     raw scraped OSM tiles + raw grid table
│   └── clean/                   cleaned dataset and column metadata
├── models/                      final_model.joblib, model_info.json
├── reports/                     tuning comparison, cleaning log, outlier summary, figures/
└── requirements.txt             dependencies for notebooks and the data pipeline
```

## Reproduce the project

**Run the web app locally**
```bash
git clone https://github.com/hamnakhan08/lahore-accessibility-gap-prediction.git
cd lahore-accessibility-gap-prediction
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
python tests/test_app.py                               # optional smoke tests
```
Place search and area names need an internet connection; without it the app falls back to a built-in list of well-known places.

**Re-run the whole pipeline**
```bash
pip install -r requirements.txt
python src/01_scrape_osm.py            # optional: raw tiles are already in data/raw/osm/
python src/02_download_worldpop.py     # large raster (git-ignored), needed only to rebuild the grid
python src/03_build_grid_dataset.py    # -> data/raw/grid_raw.csv
jupyter notebook                        # run notebooks 01 -> 02 -> 03 in order
```
The cleaned dataset and the trained model are already included, so notebooks 02 and 03 and the app run without re-scraping.

**Deploy:** Streamlit Community Cloud → new app → this repository, branch `main`, main file `app/streamlit_app.py`.

## Limitations
* OpenStreetMap is incomplete in places; many cells have no mapped building although people live there.
* WorldPop values are modelled estimates, averaged over 500 m cells.
* The label is our own proximity-based definition, not official ground truth. It measures straight-line distance to *mapped* facilities, not quality, capacity, opening hours, roads or travel time.
* The model has no road-network or land-use information and depends strongly on population.
* Predictions are for Lahore at one point in time; do not use them for other cities or for the future.
* Cells close to a class boundary are easily confused; predictions with confidence below 60 % are flagged in the app.
* **Not an official urban-planning tool** - use it to explore areas that deserve a closer look.


## Licences and attribution
* Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the ODbL.
* Population data: WorldPop (www.worldpop.org), CC BY 4.0.
* Place search uses the Nominatim service of the OpenStreetMap Foundation within its usage policy.
* This is a university course project; results are estimates and must not be used for real planning decisions.
