"""Smoke tests for the Streamlit app (run: python tests/test_app.py)."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def fresh():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def msgs(at):
    return [m.value for m in at.error] + [m.value for m in at.warning]


def test_loads_without_exception():
    at = fresh()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4


def test_landmark_prediction():
    at = fresh()
    assert not at.exception
    assert any("Predicted accessibility-gap risk" in m.value for m in at.markdown)


def test_custom_coordinates_empty_and_invalid():
    at = fresh()
    at.selectbox[0].select("Custom coordinates").run()
    assert not at.exception and any("Enter a latitude" in i.value for i in at.info)
    at.number_input[0].set_value(10.0); at.number_input[1].set_value(10.0).run()          # far away from Lahore
    assert not at.exception and any("No populated grid cell" in e.value for e in at.error)


def test_manual_missing_and_valid_and_extreme():
    at = fresh()
    at.radio[0].set_value("Enter values manually (what-if)").run()
    at.button[0].click().run()                                                           # all fields empty
    assert not at.exception and sum("missing" in e.value for e in at.error) == 5
    for ni, v in zip(at.number_input, [3000, 20, 0.3, 2500, 12]):
        ni.set_value(v)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("Predicted accessibility-gap risk" in m.value for m in at.markdown)
    at.number_input[0].set_value(5_000_000.0)
    at.button[0].click().run()
    assert not at.exception and any("outside the range" in w.value for w in at.warning)
    at.number_input[2].set_value(1.7)
    at.button[0].click().run()
    assert not at.exception and any("share between 0 and 1" in e.value for e in at.error)


def test_map_filters():
    at = fresh()
    at.multiselect[0].set_value([]).run()
    assert not at.exception and any("select at least one class" in i.value for i in at.info)
    at.multiselect[0].set_value(["High"]); at.checkbox[0].check().run()
    assert not at.exception


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
