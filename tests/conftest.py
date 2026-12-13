import numpy as np
import pytest
from scipy.io import savemat

from soh_agent.data import build_db
from soh_agent.retriever import Retriever
from soh_agent.tools import make_tools

DOCS = __import__("pathlib").Path(__file__).parents[1] / "docs"


def fake_mat(path, n_cycles, fade, seed):
    """NASA .mat와 같은 구조의 합성 파일. 충전 사이클을 섞어 필터링도 검증."""
    rng = np.random.default_rng(seed)
    cycles = []
    for i in range(n_cycles):
        cap = 1.9 - fade * i + rng.normal(0, 0.003)
        t = np.arange(0, 3600 * cap / 2.0, 10.0)
        cycles.append({"type": "charge", "ambient_temperature": 24, "time": 0,
                       "data": {"Voltage_measured": t * 0 + 4.2, "Time": t}})
        cycles.append({"type": "discharge", "ambient_temperature": 24, "time": 0,
                       "data": {"Voltage_measured": 4.2 - 1.5 * t / t[-1],
                                "Current_measured": t * 0 - 2.0,
                                "Temperature_measured": 24 + 14 * t / t[-1],
                                "Time": t, "Capacity": cap}})
    savemat(path, {path.stem: {"cycle": cycles}})


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    for name, fade, seed in [("B0005", 0.004, 1), ("B0006", 0.005, 2), ("B0007", 0.0035, 3)]:
        fake_mat(d / f"{name}.mat", 120, fade, seed)
    build_db(d, d / "cycles.duckdb")
    return d / "cycles.duckdb"


@pytest.fixture(scope="session")
def tools(db_path):
    return make_tools(db_path, Retriever(DOCS))
