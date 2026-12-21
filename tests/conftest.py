# AI-written (Claude, Anthropic). See CONTRIBUTIONS.md for origin and disclosure.
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def data_dir():
    return DATA
