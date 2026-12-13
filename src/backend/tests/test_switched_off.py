import importlib
import sys

import pytest
from fastapi.testclient import TestClient

from app.main import app


def test_integration_routes_are_not_mounted():
    client = TestClient(app)
    assert client.post("/api/fhir/analyze", json={}).status_code == 404
    assert client.get("/api/cds-hooks/services").status_code == 404


@pytest.mark.parametrize("module", ["app.mcp_server", "app.api.fhir", "app.tools.cds_hooks"])
def test_switched_off_modules_refuse_to_import(module):
    sys.modules.pop(module, None)
    with pytest.raises(RuntimeError, match="Switched off"):
        importlib.import_module(module)
