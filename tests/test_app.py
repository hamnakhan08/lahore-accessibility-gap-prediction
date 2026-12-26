"""Smoke tests for the Streamlit app (run: python tests/test_app.py). No internet needed."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))
import backend as bk  # noqa: E402  (same module object that the app imports)

APP = str(APP_DIR / "streamlit_app.py")
bk._MIN_INTERVAL = 0


def offline():
    def boom(*a, **k):
        raise RuntimeError("no network")
    bk._get = boom
    bk._reverse_cache.clear(); bk._search_cache.clear()


def fresh():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def texts(at):
    return [m.value for m in at.markdown] + [i.value for i in at.info] + [w.value for w in at.warning] + \
           [e.value for e in at.error] + [s.value for s in at.success]


def has(at, needle):
    return any(needle in t for t in texts(at))


def test_loads_without_exception():
    offline()
    at = fresh()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4 and has(at, "Pick a place")


def test_pin_gives_prediction_and_name_fallback():
    offline()
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["pin"] = {"lat": 31.5134, "lon": 74.3333, "name": None, "source": "map"}   # as if clicked
    at.run()
    assert not at.exception, at.exception
    assert has(at, "Predicted accessibility-gap risk") and has(at, "near Gaddafi Stadium")        # offline label


def test_online_area_name_for_pin():
    offline()
    bk._get = lambda path, params: {"address": {"neighbourhood": "Johar Town", "city": "Lahore"}}
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["pin"] = {"lat": 31.4697, "lon": 74.2728, "name": None, "source": "map"}
    at.run()
    assert not at.exception and has(at, "📍 Johar Town")


def test_search_by_area_name():
    offline()
    at = fresh()
    at.radio(key="method").set_value("🔎 Searching an area name").run()
    at.text_input[0].set_value("johar")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert has(at, "📍 Johar Town") and has(at, "Predicted accessibility-gap risk")
    assert has(at, "Online place search is not available")            # honest notice when the network is down
    at.text_input[0].set_value("ab"); at.button[0].click().run()
    assert not at.exception and has(at, "at least 3 letters")


def test_coordinates_empty_invalid_outside_and_valid():
    offline()
    at = fresh()
    at.radio(key="method").set_value("⌖ Typing coordinates").run()
    at.button[0].click().run()
    assert not at.exception and has(at, "enter both latitude and longitude")
    at.number_input[0].set_value(95.0); at.number_input[1].set_value(74.3); at.button[0].click().run()
    assert not at.exception and has(at, "not valid")
    at.number_input[0].set_value(10.0); at.number_input[1].set_value(10.0); at.button[0].click().run()
    assert not at.exception and has(at, "outside the study area") and at.session_state["pin"]["lat"] == 10.0
    at.number_input[0].set_value(31.5105); at.number_input[1].set_value(74.3436); at.button[0].click().run()
    assert not at.exception and has(at, "Predicted accessibility-gap risk") and has(at, "near ")


def test_manual_missing_valid_extreme():
    offline()
    at = fresh()
    at.radio[0].set_value("Enter values manually (what-if)").run()
    at.button[0].click().run()
    assert not at.exception and sum("missing" in e.value for e in at.error) == 5
    for ni, v in zip(at.number_input, [3000, 20, 0.3, 2500, 12]):
        ni.set_value(v)
    at.button[0].click().run()
    assert not at.exception and not at.error and has(at, "Predicted accessibility-gap risk")
    at.number_input[0].set_value(5_000_000.0); at.button[0].click().run()
    assert not at.exception and has(at, "outside the range")
    at.number_input[2].set_value(1.7); at.button[0].click().run()
    assert not at.exception and has(at, "share between 0 and 1")


def test_map_tab_filters():
    offline()
    at = fresh()
    at.multiselect[0].set_value([]).run()
    assert not at.exception and has(at, "select at least one class")
    at.multiselect[0].set_value(["High"]); at.checkbox[0].check().run()
    assert not at.exception


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
