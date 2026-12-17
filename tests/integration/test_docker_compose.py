
"""Pruebas de integración de la configuración Docker Compose."""

import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_docker_compose_configuration() -> None:
    """Validar la configuración declarada en compose.yaml."""

    if shutil.which("docker") is None:
        pytest.skip("Docker no está instalado")

    result = subprocess.run(
        ["docker", "compose", "config", "--quiet"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
