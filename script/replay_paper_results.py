"""Replay and check two published SFTS model fits.

Run ``python script/replay_paper_results.py`` with the modeling notebooks' Python
dependencies installed: numpy, scipy, pandas, matplotlib, seaborn, lmfit,
scikit-learn, and openpyxl. The figures and tables are saved to paper_outcome/.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA = ROOT / "Source Data files"
OUTPUT_PATH = re.compile(r"""(['"])(?:\./|(?:\.\./)+)outcome/([^'"\n]+)\1""")

# Anhui 2023 was reconstructed from the fitted cases in Fig. 3 and the R series
# in Supplementary Fig. 4. Ma'anshan 2019 uses the original fit report values.
ANHUI_2023 = {
    "first": {
        "beta0": 0.12644188913473203,
        "alpha": 1.7336763138456648,
        "T": 52,
        "S2_0": 808589.5399453935,
        "S3_0": 1427.6066974157227,
    },
    "second": {
        "beta0": 0.0016516628725811535,
        "alpha": 12.079017830099713,
        "T": 21.34058673460725,
    },
}
MAANSHAN_2019 = {
    "first": {
        "beta0": 0.0196008,
        "alpha": -5.12358624,
        "T": 52,
        "S2_0": 1003.48237,
        "S3_0": 1540.51856,
    },
}


def replay(region, year, notebook_path, paper_parameters):
    source = SOURCE_DATA / "Fig3" / region / f"model_fitting_results_{year}.csv"
    cases = pd.read_csv(source)
    # The original notebooks index each year's case series by week position.
    weekly = cases.set_index("Day")["Actual_Daily_Cases"].reindex(range(1, int(cases["Day"].max()) + 1))

    def evaluate_paper_fit(segment, model, params, time):
        values = paper_parameters[segment]
        fixed = params.copy()
        if values.keys() != fixed.keys():
            raise ValueError(f"Published parameters do not match the model for {region}, {segment}")
        for name, value in values.items():
            fixed[name].set(value=value, vary=False)
            if fixed[name].value != value:
                raise ValueError(f"Published parameter {name} is outside the model bounds")
        return SimpleNamespace(
            params=fixed,
            best_fit=model.eval(params=fixed, t=time),
            fit_report=lambda: f"Evaluated {region} {year}, {segment} segment at the paper parameters",
        )

    def output_path(match):
        path = ROOT / "paper_outcome" / match[2]
        path.parent.mkdir(parents=True, exist_ok=True)
        return repr(str(path))

    scope = {f"I_{year}": weekly, "evaluate_paper_fit": evaluate_paper_fit}
    cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
    selected = False
    for index, cell in enumerate(cells):
        code = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and re.fullmatch(r"## 20\d{2}", code.strip()):
            if selected:
                break
            selected = code.strip() == f"## {year}"
        if cell["cell_type"] == "code" and (index < 2 or selected):
            code = OUTPUT_PATH.sub(output_path, code)
            exec(compile(code, f"{notebook_path} [cell {index}]", "exec"), scope)

    published_r_path = SOURCE_DATA / "Supplementary Fig4" / region / f"R_{year}.xlsx"
    published_r = pd.read_excel(published_r_path).iloc[:, 0].to_numpy()
    calculated_r = np.asarray(scope[f"R_{year}"])
    np.testing.assert_allclose(calculated_r, published_r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(scope[f"result_{year}"], cases["Fitted_Daily_Cases"], rtol=0, atol=1e-6)
    print(f"{region} {year}: {len(calculated_r)} weeks, mean R = {calculated_r.mean():.6f}")


if __name__ == "__main__":
    matplotlib.use("Agg")
    replay("Anhui province", 2023, ROOT / "script/SFTS_MMDM.ipynb", ANHUI_2023)
    replay("Ma'anshan", 2019, ROOT / "script/Cities/Ma'anshan.ipynb", MAANSHAN_2019)
