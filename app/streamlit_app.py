"""Streamlit frontend: Lahore public-facility accessibility-gap risk (CS4135 Deliverable 3)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend as bk  # noqa: E402

try:                                   # interactive Leaflet map with click support (optional dependency)
    import folium
    from streamlit_folium import st_folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

ROOT = bk.ROOT
COLORS = {"Low": "#4daf4a", "Moderate": "#ff9f1c", "High": "#d62728"}

st.set_page_config(page_title="Lahore Accessibility Gap Risk", page_icon="🏙️", layout="wide")


# ---------------------------------------------------------------- small helpers (work on old and new Streamlit)
def plot(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_image(rel_path, caption):
    p = ROOT / rel_path
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.info(f"Figure not available: {rel_path}")


def map_fig(df, color_col, hover, zoom=9.6, height=560, highlight=None):
    scatter = getattr(px, "scatter_map", None) or px.scatter_mapbox
    style = {"map_style": "open-street-map"} if hasattr(px, "scatter_map") else {"mapbox_style": "open-street-map"}
    fig = scatter(df, lat="lat", lon="lon", color=color_col, color_discrete_map=COLORS,
                  category_orders={color_col: bk.CLASSES}, hover_name="cell_id", hover_data=hover,
                  zoom=zoom, height=height, opacity=0.75, center={"lat": 31.50, "lon": 74.33}, **style)
    fig.update_traces(marker=dict(size=7))
    if highlight is not None:
        hl = scatter(pd.DataFrame([highlight]), lat="lat", lon="lon", **style)
        hl.update_traces(marker=dict(size=20, color="#1f3b73"), name="selected", showlegend=False)
        for t in hl.data:
            fig.add_trace(t)
        fig.update_layout(map_center={"lat": highlight["lat"], "lon": highlight["lon"]}, map_zoom=12.5) \
            if hasattr(px, "scatter_map") else fig.update_layout(
                mapbox_center={"lat": highlight["lat"], "lon": highlight["lon"]}, mapbox_zoom=12.5)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="Risk class")
    return fig


@st.cache_resource(show_spinner="Loading data and model ...")
def get_artifacts():
    df = bk.load_data()
    model, source = bk.load_model(df)
    return bk.add_predictions(df, model), model, source, bk.load_info(), bk.load_columns()


try:
    DF, MODEL, MODEL_SOURCE, INFO, COLS = get_artifacts()
except bk.AppDataError as err:
    st.error(f"The app could not start: {err}")
    st.stop()
except Exception as err:                       # never show a raw traceback to the user
    st.error(f"Unexpected problem while loading the app ({type(err).__name__}). Please reload the page.")
    st.stop()

RANGES = bk.feature_ranges(DF)
HELD = DF[DF.held_out]


def result_box(res):
    color = COLORS[res["label"]]
    st.markdown(
        f"<div style='padding:18px;border-radius:10px;background:{color}22;border:2px solid {color}'>"
        f"<span style='font-size:15px'>Predicted accessibility-gap risk</span><br>"
        f"<span style='font-size:38px;font-weight:700;color:{color}'>{res['label']}</span>"
        f"<span style='font-size:16px'> &nbsp; confidence {res['confidence']:.0%}</span></div>", unsafe_allow_html=True)
    bar = go.Figure(go.Bar(x=list(res["proba"].values()), y=list(res["proba"].keys()), orientation="h",
                           marker_color=[COLORS[c] for c in res["proba"]], text=[f"{v:.0%}" for v in res["proba"].values()]))
    bar.update_layout(height=190, margin=dict(l=0, r=10, t=10, b=0), xaxis=dict(range=[0, 1], tickformat=".0%"),
                      yaxis=dict(autorange="reversed"))
    plot(bar)
    if res["low_confidence"]:
        st.warning("Low confidence (top probability below 60 %). Treat this prediction as uncertain - the cell is "
                   "probably close to a class boundary.")


# ---------------------------------------------------------------- header + sidebar
st.title("🏙️ Public-Facility Accessibility-Gap Risk in Lahore")
st.caption("CS4135 Data Science Technologies - estimates the risk that a 500 m grid cell has many people but few nearby "
           "schools, hospitals, clinics or parks (based on mapped data, not official planning decisions).")

with st.sidebar:
    st.header("About")
    st.write("Each record is a 500 m x 500 m cell of Lahore. Inputs come from **OpenStreetMap** (buildings) and "
             "**WorldPop** (population). The risk class is defined from distances to the nearest mapped school, "
             "clinic, hospital and park, weighted by population.")
    st.metric("Grid cells in the study area", f"{len(DF):,}")
    st.metric("Final model", INFO["model"])
    st.metric("Test macro-F1 (held-out areas)", f"{INFO['test_f1_macro']:.2f}")
    if MODEL_SOURCE != "saved model":
        st.warning(f"Model source: {MODEL_SOURCE}.")
    st.caption("Estimates only - not an official urban-planning tool.")

tab_pred, tab_map, tab_find, tab_info = st.tabs(["🔮 Predict", "🗺️ Risk map", "📊 Main findings", "📚 Data & limitations"])

# ---------------------------------------------------------------- tab 1: predict
def set_pin(lat, lon, name=None, source=""):
    st.session_state["pin"] = {"lat": float(lat), "lon": float(lon), "name": name, "source": source}


def on_pick_result():
    res = st.session_state.get("search_results") or []
    i = st.session_state.get("search_choice", 0)
    if 0 <= i < len(res):
        set_pin(res[i]["lat"], res[i]["lon"], res[i]["name"], "search")


def build_pick_map(pin, cell):
    centre = [pin["lat"], pin["lon"]] if pin else [31.50, 74.33]
    m = folium.Map(location=centre, zoom_start=14 if pin else 10, tiles="OpenStreetMap", prefer_canvas=True,
                   control_scale=True)
    for cls in bk.CLASSES:                                 # compact GeoJSON points (much smaller than one marker per cell)
        pts = DF.loc[DF.pred_class == cls, ["lat", "lon"]]
        fc = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [round(lo, 5), round(la, 5)]}}
            for la, lo in zip(pts.lat, pts.lon)]}
        folium.GeoJson(fc, name=f"{cls} risk", marker=folium.CircleMarker(
            radius=3, weight=0, fill=True, fill_color=COLORS[cls], fill_opacity=0.7)).add_to(m)
    if cell is not None:                                   # outline of the selected 500 m cell
        h = 0.5 * 0.0045                                   # half a cell in degrees latitude (~250 m)
        w = h / np.cos(np.radians(cell["lat"]))
        folium.Rectangle([[cell["lat"] - h, cell["lon"] - w], [cell["lat"] + h, cell["lon"] + w]],
                         color="#1f3b73", weight=3, fill=False).add_to(m)
    if pin:
        folium.Marker(centre, tooltip="Selected point", icon=folium.Icon(color="darkblue", icon="map-marker", prefix="fa")).add_to(m)
    return m


def show_cell_result(cell, dist, label):
    res = bk.predict_one(MODEL, {k: float(cell[k]) for k in bk.INPUT_FIELDS})
    result_box(res)
    st.markdown(f"**Grid cell {cell['cell_id']}** - {dist * 1000:.0f} m from the selected point")
    k1, k2 = st.columns(2)
    k1.metric("Estimated population", f"{cell['pop_total']:,.0f}")
    k2.metric("Mapped buildings", f"{cell['building_count']:.0f}")
    k3, k4 = st.columns(2)
    k3.metric("Reference class", cell["risk_class"], help="Class defined from distances to mapped facilities "
              "(the label the model was trained to reproduce).")
    k4.metric("Nearest mapped school", f"{cell['dist_school_m'] / 1000:.1f} km")
    if cell["held_out"]:
        st.success("This cell lies in an area that was **held out** while training, so the prediction is a fair test.")
    else:
        st.info("This cell lies in the **training** area, so agreement with the reference class is optimistic.")
    if cell["building_count"] == 0:
        st.warning("No buildings are mapped in this cell. OpenStreetMap is often incomplete, so the model relies "
                   "mostly on population here.")


with tab_pred:
    mode = st.radio("How do you want to predict?", ["Look up a place in Lahore", "Enter values manually (what-if)"],
                    horizontal=True)
    if mode.startswith("Look up"):
        method = st.radio("Choose the place by", ["📍 Clicking on the map", "🔎 Searching an area name",
                                                  "⌖ Typing coordinates"], horizontal=True, key="method")
        if method.startswith("🔎"):
            with st.form("search_form"):
                q = st.text_input("Area, neighbourhood or place in Lahore",
                                  placeholder="e.g. Johar Town, DHA Phase 5, Gulberg, Shahdara, Allama Iqbal Town")
                searched = st.form_submit_button("Search")
            if searched:
                found, notice = bk.search_places(q)
                st.session_state["search_results"], st.session_state["search_notice"] = found, notice
                st.session_state["search_choice"] = 0
                if found:
                    set_pin(found[0]["lat"], found[0]["lon"], found[0]["name"], "search")
            if st.session_state.get("search_notice"):
                st.warning(st.session_state["search_notice"])
            results = st.session_state.get("search_results") or []
            if results:
                st.selectbox("Matching places (pick another if the first is not the one you mean)",
                             range(len(results)), format_func=lambda i: results[i]["name"], key="search_choice",
                             on_change=on_pick_result)
        elif method.startswith("⌖"):
            with st.form("coord_form"):
                c_a, c_b = st.columns(2)
                in_lat = c_a.number_input("Latitude", value=None, format="%.5f", placeholder="e.g. 31.5204")
                in_lon = c_b.number_input("Longitude", value=None, format="%.5f", placeholder="e.g. 74.3587")
                located = st.form_submit_button("Locate")
            if located:
                if in_lat is None or in_lon is None:
                    st.error("Please enter both latitude and longitude.")
                elif not (-90 <= in_lat <= 90 and -180 <= in_lon <= 180):
                    st.error("These coordinates are not valid (latitude -90..90, longitude -180..180).")
                else:
                    set_pin(in_lat, in_lon, None, "coordinates")
        else:
            st.caption("Click anywhere on the map below to drop a pin. The nearest grid cell is analysed.")

        pin = st.session_state.get("pin")
        cell = dist = None
        if pin:
            cell, dist = bk.nearest_cell(DF, pin["lat"], pin["lon"])
        left, right = st.columns([3, 2])
        with left:
            if HAS_FOLIUM:
                fmap = build_pick_map(pin, cell)
                try:
                    out = st_folium(fmap, height=520, returned_objects=["last_clicked"], key="pick_map",
                                    use_container_width=True)
                except TypeError:
                    out = st_folium(fmap, height=520, returned_objects=["last_clicked"], key="pick_map")
                clk = (out or {}).get("last_clicked")
                if clk:
                    token = (round(clk["lat"], 6), round(clk["lng"], 6))
                    if token != st.session_state.get("_seen_click"):          # a NEW click
                        st.session_state["_seen_click"] = token
                        set_pin(clk["lat"], clk["lng"], None, "map")
                        st.rerun()
                st.caption("Dots = predicted risk of each 500 m cell (green Low, orange Moderate, red High). "
                           "Map (c) OpenStreetMap contributors.")
            else:
                st.info("Clicking on the map needs the package `streamlit-folium`; search and coordinates still work.")
                plot(map_fig(DF, "pred_class", {"pop_total": ":.0f", "lat": False, "lon": False},
                             highlight=pin if pin else None))
        with right:
            if not pin:
                st.info("Pick a place: click on the map, search an area name, or type coordinates.")
            else:
                name = pin["name"]
                if not name:
                    name, online = bk.describe_point(pin["lat"], pin["lon"])
                st.markdown(f"#### 📍 {name}")
                st.caption(f"Latitude {pin['lat']:.5f}, longitude {pin['lon']:.5f}")
                if cell is not None:
                    show_cell_result(cell, dist, name)
                elif dist is None:
                    st.error("These coordinates are not valid.")
                elif not bk.in_study_area(pin["lat"], pin["lon"]):
                    st.error("This point is outside the study area (lat 31.30-31.68, lon 74.10-74.55). "
                             "Please choose a place inside Lahore.")
                else:
                    st.warning(f"No populated grid cell within 1.5 km of this point (nearest is {dist:.1f} km away). "
                               "Cells with fewer than one estimated person were removed, so the model cannot "
                               "make a prediction here. Try a nearby built-up place.")
    else:
        st.write("Enter the characteristics of a (real or imaginary) cell. The app derives *people per building* itself.")
        with st.form("manual"):
            a, b = st.columns(2)
            pop = a.number_input("Estimated population in the cell", value=None, min_value=0.0, step=100.0,
                                 placeholder=f"typical {DF.pop_total.median():.0f}")
            bld = a.number_input("Mapped buildings in the cell", value=None, min_value=0.0, step=1.0,
                                 placeholder="e.g. 25")
            share = a.number_input("Share of small buildings (< 50 m2), 0-1", value=None, min_value=0.0, step=0.05,
                                   placeholder="e.g. 0.30")
            npop = b.number_input("Average population of the 8 neighbouring cells", value=None, min_value=0.0,
                                  step=100.0, placeholder="e.g. 2000")
            nbld = b.number_input("Average mapped buildings of the 8 neighbours", value=None, min_value=0.0,
                                  step=1.0, placeholder="e.g. 10")
            go_btn = st.form_submit_button("Predict risk")
        if go_btn:
            clean, errors, warns = bk.validate_inputs(
                {"pop_total": pop, "building_count": bld, "small_building_share": share,
                 "nbr_pop_mean": npop, "nbr_building_count_mean": nbld}, RANGES)
            for e in errors:
                st.error(e)
            for w in warns:
                st.warning(w)
            if clean is not None:
                result_box(bk.predict_one(MODEL, clean))
        else:
            st.info("Fill in all fields and press **Predict risk**. Leaving a field empty or entering an impossible "
                    "value shows a message instead of a prediction.")

# ---------------------------------------------------------------- tab 2: map
with tab_map:
    m1, m2, m3 = st.columns([1.2, 1.5, 1.2])
    which = m1.radio("Colour cells by", ["Predicted class", "Reference class (from facility distances)"])
    shown = m2.multiselect("Risk classes to show", bk.CLASSES, default=bk.CLASSES)
    only_held = m3.checkbox("Only held-out test areas", value=False)
    col = "pred_class" if which.startswith("Predicted") else "risk_class"
    view = DF[DF[col].isin(shown)]
    if only_held:
        view = view[view.held_out]
    if view.empty:
        st.info("Nothing to show with the current filters - select at least one class.")
    else:
        plot(map_fig(view, col, {"pop_total": ":.0f", "building_count": True, "pred_class": True, "risk_class": True,
                                 "confidence": ":.0%", "lat": False, "lon": False}))
        counts = view[col].value_counts().reindex(bk.CLASSES).fillna(0).astype(int)
        st.write("Cells shown: " + " | ".join(f"**{c}**: {n:,}" for c, n in counts.items()))
    st.caption("Each dot is a 500 m cell. Map tiles (c) OpenStreetMap contributors.")

# ---------------------------------------------------------------- tab 3: findings
with tab_find:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    yt = HELD.risk_class.map({c: i for i, c in enumerate(bk.CLASSES)}).values
    yp = HELD.pred_class.map({c: i for i, c in enumerate(bk.CLASSES)}).values
    f1m, rec_high, acc = f1_score(yt, yp, average="macro"), recall_score(yt, yp, labels=[2], average="macro"), accuracy_score(yt, yp)
    st.subheader("How well does the model work on areas it never saw?")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Macro-F1", f"{f1m:.2f}", help="Average F1 over the three classes; fair for imbalanced classes.")
    q2.metric("Recall of High risk", f"{rec_high:.0%}", help="Share of truly High-risk cells that the model finds.")
    q3.metric("Accuracy", f"{acc:.0%}")
    q4.metric("Held-out cells", f"{len(HELD):,}")

    g1, g2 = st.columns(2)
    with g1:
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2], normalize="true")
        fig = go.Figure(go.Heatmap(z=cm, x=bk.CLASSES, y=bk.CLASSES, colorscale="Blues", zmin=0, zmax=1,
                                   text=[[f"{v:.0%}" for v in r] for r in cm], texttemplate="%{text}"))
        fig.update_layout(title="Confusion matrix on held-out areas (row = true class)", xaxis_title="Predicted",
                          yaxis_title="Reference class", yaxis=dict(autorange="reversed"), height=380,
                          margin=dict(l=0, r=0, t=50, b=0))
        plot(fig)
    with g2:
        both = pd.DataFrame({"Reference": DF.risk_class.value_counts(), "Predicted": DF.pred_class.value_counts()}) \
            .reindex(bk.CLASSES).reset_index(names="class").melt(id_vars="class", var_name="type", value_name="cells")
        fig = px.bar(both, x="class", y="cells", color="type", barmode="group",
                     title="Number of cells per class (all cells)", height=380)
        fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
        plot(fig)

    g3, g4 = st.columns(2)
    with g3:
        d = DF.assign(ring=pd.cut(bk.km_from_centre(DF), [0, 5, 10, 15, 20, 100],
                                  labels=["0-5", "5-10", "10-15", "15-20", "20+"]))
        share = d.groupby("ring", observed=True).risk_class.value_counts(normalize=True).rename("share").reset_index()
        fig = px.bar(share, x="ring", y="share", color="risk_class", color_discrete_map=COLORS,
                     category_orders={"risk_class": bk.CLASSES}, title="Reference risk by distance from the centre (km)",
                     height=380)
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=50, b=0))
        plot(fig)
    with g4:
        smp = DF.sample(min(2500, len(DF)), random_state=1)
        fig = px.scatter(smp, x=np.log1p(smp.building_count), y=np.log1p(smp.pop_total), color="risk_class",
                         color_discrete_map=COLORS, category_orders={"risk_class": bk.CLASSES}, opacity=0.6,
                         labels={"x": "log(1 + mapped buildings)", "y": "log(1 + population)"},
                         title="Population vs mapped buildings per cell", height=380)
        fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
        plot(fig)

    st.subheader("Model comparison (before and after hyper-parameter tuning)")
    tc = ROOT / "reports" / "tuning_comparison.csv"
    if tc.exists():
        t = pd.read_csv(tc)
        long = t.melt(id_vars="model", value_vars=["test_f1_before", "test_f1_after"], var_name="stage", value_name="macro-F1")
        long["stage"] = long.stage.map({"test_f1_before": "default", "test_f1_after": "tuned"})
        fig = px.bar(long, x="model", y="macro-F1", color="stage", barmode="group", height=360,
                     title="Test macro-F1 of the four models")
        fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
        plot(fig)
    else:
        st.info("Tuning comparison file not found.")

    fi1, fi2 = st.columns(2)
    with fi1:
        show_image("reports/figures/permutation_importance.png", "Which inputs matter most (permutation importance)")
    with fi2:
        show_image("reports/figures/mutual_information.png", "Mutual information between inputs and risk class")

    zero = (DF.building_count == 0).mean()
    st.subheader("Key findings")
    st.markdown(
        f"- The {INFO['model']} reaches macro-F1 **{f1m:.2f}** and finds **{rec_high:.0%}** of High-risk cells in areas it never saw.\n"
        f"- **Population is the strongest signal.** Without any population feature the held-out macro-F1 falls from "
        f"{INFO['test_f1_macro']:.2f} to {INFO['test_f1_without_population']:.2f}. (The risk class itself uses population, so some overlap is by design.)\n"
        f"- **{zero:.0%} of cells have no mapped building** in OpenStreetMap, so building features are often empty.\n"
        f"- Risk is not uniform: it changes with distance from the centre, as the chart above shows.")

# ---------------------------------------------------------------- tab 4: data and limitations
with tab_info:
    st.subheader("Where the data comes from")
    st.markdown(
        "- **OpenStreetMap** (Overpass API): building footprints and the locations of schools, hospitals, clinics and parks, "
        "collected tile by tile with a polite request rate. (c) OpenStreetMap contributors, ODbL.\n"
        "- **WorldPop** (2020, 100 m): estimated population per pixel, summed into 500 m cells. CC BY 4.0.\n"
        "- Lahore (lat 31.30-31.68, lon 74.10-74.55) is divided into 500 m cells; cells with fewer than one person are dropped.\n"
        "- No personal data is collected or shown.")
    st.subheader("How the risk class is defined")
    ref = COLS.get("reference_distance_m", {})
    w = COLS.get("weights", {})
    st.markdown(
        "For each cell we take the straight-line distance to the nearest mapped school, clinic, hospital and park, compare it "
        "with a reference distance (" + ", ".join(f"{k} {v / 1000:g} km" for k, v in ref.items()) + "), combine the four "
        "shortfalls with weights (" + ", ".join(f"{k} {v:.0%}" for k, v in w.items()) + ") and multiply by the cell's "
        "population percentile. The score is cut at its 50th and 80th percentile into **Low (about 50 %)**, "
        "**Moderate (30 %)** and **High (20 %)**. Reference distances and weights are our assumptions, not official standards.")
    st.subheader("The model")
    st.markdown(
        f"{INFO['model']}, tuned with cross-validated search; inputs after feature selection: "
        + ", ".join(f"`{f}`" for f in INFO["features_used"]) + ". Facility distances are **not** model inputs (to avoid leakage). "
        f"Validation uses spatially separated 4 km blocks (cross-validation macro-F1 {INFO['cv_f1_macro']:.2f}, "
        f"held-out macro-F1 {INFO['test_f1_macro']:.2f}).")
    st.subheader("Limitations - when not to trust a prediction")
    st.markdown(
        "1. **Incomplete map data.** Many cells have no mapped building although people live there; the model then relies on population.\n"
        "2. **Near class boundaries** the classes are cut from a continuous score, so cells close to a cut-off are easily mixed up. "
        "Predictions with confidence below 60 % are flagged.\n"
        "3. **The label is our own definition**, based on straight-line distance to *mapped* facilities. It ignores quality, capacity, "
        "opening hours, roads and travel time.\n"
        "4. **Population estimates are modelled**, not counted, and are averaged over 500 m cells.\n"
        "5. **Strong dependence on population:** removing population features lowers the score a lot (see Main findings).\n"
        "6. **No road or land-use information** is used by the model.\n"
        "7. **Only Lahore, only one point in time.** Do not use it for other cities or for future conditions; manual inputs outside the "
        "training range are flagged as extrapolation.\n"
        "8. **Not an official planning tool**; use it to explore areas that deserve a closer look.")
    st.caption("Group: M. Hamza, Hamna Khan, Hafiz M. Ahmad Madni - CS4135 Data Science Technologies.")
