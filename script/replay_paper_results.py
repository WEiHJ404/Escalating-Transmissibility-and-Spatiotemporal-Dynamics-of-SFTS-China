"""Reproduce the 30 published region-year SFTS model results.

Run ``python script/replay_paper_results.py`` with the modeling notebooks' Python
dependencies installed: numpy, scipy, pandas, matplotlib, seaborn, lmfit,
scikit-learn, and openpyxl. The figures and tables are saved to paper_outcome/.

The parameter manifest uses the archived notebook fit reports. Anhui 2023 is
the exception, reconstructed from the fitted cases in Fig. 3 and the R series
in Supplementary Fig. 4. Both the fitted cases and weekly R values are checked
against the published source data.

For Lu'an 2023, the published weekly source series averages 2.281666... and
Fig. 4 labels the point 2.281. This script verifies the weekly source series.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parent
ROOT = SCRIPT.parent
SOURCE_DATA = ROOT / "Source Data files"
NOTEBOOKS = {
    "Anhui province": "SFTS_MMDM.ipynb",
    "Anqing": "Cities/Anqing.ipynb",
    "Chuzhou": "Cities/Chuzhou.ipynb",
    "Hefei": "Cities/Hefei.ipynb",
    "Lu'an": "Cities/Lu'an.ipynb",
    "Ma'anshan": "Cities/Ma'anshan.ipynb",
}
OUTPUT_PATH = re.compile(r"""(['"])(?:\./|(?:\.\./)+)outcome/([^'"\n]+)\1""")
FIT_CALL = re.compile(
    r"(?m)^([ \t]*)(result_([12]))[ \t]*=[ \t]*(\w+)\.fit\(\s*\w+,\s*(\w+),\s*t\s*=\s*(\w+)\s*\)"
)
R_TOLERANCE = 1e-6
# Archived fit reports retain limited parameter precision.
CASE_TOLERANCE = 0.005


def saved_fit_call(match):
    indent, result, segment_number, model, params, time = match.groups()
    segment = {"1": "first", "2": "second"}[segment_number]
    return f'{indent}{result} = evaluate_paper_fit("{segment}", {model}, {params}, {time})'


def output_path(match):
    path = ROOT / "paper_outcome" / match[2]
    path.parent.mkdir(parents=True, exist_ok=True)
    return repr(str(path))


def replay_year(region, year, notebook_path, cells, parameters, scope):
    cases = pd.read_csv(SOURCE_DATA / "Fig3" / region / f"model_fitting_results_{year}.csv")
    # The notebooks index each annual case series by week position.
    scope[f"I_{year}"] = cases.set_index("Day")["Actual_Daily_Cases"].reindex(
        range(1, int(cases["Day"].max()) + 1)
    )
    pending = set(parameters)

    def evaluate_paper_fit(segment, model, params, time):
        if segment not in pending:
            raise ValueError(f"Unexpected fit segment for {region} {year}: {segment}")
        values = parameters[segment]
        fixed = params.copy()
        if values.keys() != fixed.keys():
            raise ValueError(f"Published parameters do not match the model for {region} {year}, {segment}")
        for name, value in values.items():
            fixed[name].set(value=value, vary=False)
            if fixed[name].value != value:
                raise ValueError(f"Published parameter {name} is outside the bounds for {region} {year}")
        pending.remove(segment)
        return SimpleNamespace(
            params=fixed,
            best_fit=model.eval(params=fixed, t=time),
            fit_report=lambda: f"Evaluated {region} {year}, {segment} segment at the paper parameters",
        )

    scope["evaluate_paper_fit"] = evaluate_paper_fit
    for index, source in cells:
        source = OUTPUT_PATH.sub(output_path, FIT_CALL.sub(saved_fit_call, source))
        exec(compile(source, f"{notebook_path} [cell {index}]", "exec"), scope)
    if pending:
        raise ValueError(f"Unused published fit segments for {region} {year}: {sorted(pending)}")

    r_region = "Lu‘an" if region == "Lu'an" else region
    published_r = pd.read_excel(SOURCE_DATA / "Supplementary Fig4" / r_region / f"R_{year}.xlsx").iloc[:, 0]
    calculated_r = np.asarray(scope[f"R_{year}"])
    fitted_cases = np.asarray(scope[f"result_{year}"])
    group = f"{region} {year}"
    np.testing.assert_allclose(calculated_r, published_r, rtol=0, atol=R_TOLERANCE, err_msg=f"{group}: weekly R")
    np.testing.assert_allclose(
        fitted_cases, cases["Fitted_Daily_Cases"], rtol=0, atol=CASE_TOLERANCE, err_msg=f"{group}: weekly fitted cases"
    )
    np.testing.assert_equal(f"{calculated_r.mean():.3f}", f"{published_r.mean():.3f}", err_msg=f"{group}: mean R")
    print(f"{group}: {len(calculated_r)} weeks, mean R = {calculated_r.mean():.6f}", flush=True)
    return fitted_cases, calculated_r


def replay(region, notebook_path, parameters):
    cells = json.loads(notebook_path.read_text(encoding="utf-8"))["cells"]
    sections = {}
    scope = {}
    year = None
    for index, cell in enumerate(cells):
        source = "".join(cell["source"])
        heading = re.fullmatch(r"## (20\d{2})", source.strip())
        if cell["cell_type"] == "markdown" and heading:
            year = heading[1]
            sections[year] = []
        if cell["cell_type"] == "code":
            if index < 2:
                exec(compile(source, f"{notebook_path} [cell {index}]", "exec"), scope)
            elif year is not None:
                sections[year].append((index, source))
    if sections.keys() != parameters.keys():
        raise ValueError(f"Published years do not match the notebook sections for {region}")

    from matplotlib import pyplot as plt

    # The provincial notebook defines its shared model in the 2023 section.
    results = {}
    for year, year_cells in sections.items():
        results[year] = replay_year(region, year, notebook_path, year_cells, parameters[year]["segments"], scope)
        plt.close("all")
    return results


if __name__ == "__main__":
    matplotlib.use("Agg")
    fits = json.loads((SCRIPT / "paper_fit_parameters.json").read_text(encoding="utf-8"))
    if fits.keys() != NOTEBOOKS.keys():
        raise ValueError("Published parameter regions do not match the notebooks")
    verified = 0
    for region, relative_path in NOTEBOOKS.items():
        verified += len(replay(region, SCRIPT / relative_path, fits[region]))
    print(f"Verified {verified} published region-year results.")
