"""Shared pytest fixtures and configuration."""
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: marks tests as integration tests")


@pytest.fixture(autouse=True)
def _set_test_env(monkeypatch):
    """Set safe defaults for all unit tests so they don't hit real services."""
    defaults = {
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5432",
        "POSTGRES_DB": "healthrag_test",
        "POSTGRES_USER": "healthrag",
        "POSTGRES_PASSWORD": "healthrag",
        "QDRANT_HOST": "localhost",
        "QDRANT_PORT": "6333",
        "MINIO_ENDPOINT": "localhost:9000",
        "EMBED_SERVICE_URL": "http://localhost:8001",
        "KAFKA_BOOTSTRAP_SERVERS": "localhost:9092",
    }
    for key, val in defaults.items():
        if key not in os.environ:
            monkeypatch.setenv(key, val)
