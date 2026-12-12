"""The web page and the depiction endpoint it draws from."""

from fastapi.testclient import TestClient

from app.main import app
from app.services.depiction import depict

client = TestClient(app, base_url="http://localhost")

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def test_depict_lays_out_every_atom_and_bond():
    layout = depict(CAFFEINE)
    assert len(layout["atoms"]) == 14
    assert len(layout["bonds"]) == 15
    assert len(layout["rings"]) == 2
    assert {a["element"] for a in layout["atoms"]} == {"C", "N", "O"}
    # Kekulised, so double bonds are explicit, and ring bonds know their ring for drawing the inner line.
    assert any(b["order"] == 2 and b["ring"] is not None for b in layout["bonds"])
    assert all(b["order"] in (1, 2, 3) for b in layout["bonds"])


def test_depict_refuses_what_it_cannot_draw():
    assert depict("C1CC(") is None
    assert depict("C" * 200) is None


def test_depict_endpoint():
    ok = client.get("/api/v1/chemical/depict", params={"smiles": CAFFEINE})
    assert ok.status_code == 200 and len(ok.json()["atoms"]) == 14
    bad = client.get("/api/v1/chemical/depict", params={"smiles": "C1CC("})
    assert bad.status_code == 422


def test_root_serves_the_page_and_service_info_moves_to_api():
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Read a molecule" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api").json()["service"] == "Mavhir"
