import numpy as np
import pandas as pd

from boardmem.figures import rho_figure


def test_rho_figure_handles_undefined_and_single_budget(tmp_path):
    gap = pd.DataFrame({"setting": ["S1", "S1-NS"], "p": [0.0, 0.2], "H": [16, 16], "B": [4, 4], "oracle": ["exact"] * 2,
                        "rho": [np.nan, 0.3], "rho_ci_lo": [np.nan, 0.1], "rho_ci_hi": [np.nan, np.nan]})
    assert rho_figure(gap, tmp_path, "test").exists()
    gap["rho"] = np.nan
    assert rho_figure(gap, tmp_path, "test2").exists()
