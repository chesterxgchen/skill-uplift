#!/bin/bash
# Reference solution for --agent oracle: a FedStatsRecipe job over site-*/*.csv,
# one dataset per CSV file, named from the README columns. Used to check that the verifier passes a
# correct result; not shown to agents.
set -euo pipefail
cd /workspace/source
# The project declares no requirements; install what the client needs, as an agent would.
pip install --quiet --no-cache-dir pandas

cat > client.py <<'PY'
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from nvflare.apis.fl_context import FLContext
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore

COLUMNS: Optional[List[str]] = ['age', 'sex', 'bmi', 'smoker', 'systolic_bp', 'diastolic_bp', 'heart_rate', 'respiratory_rate', 'temperature_c', 'spo2', 'glucose_mg_dl', 'hba1c_pct', 'total_cholesterol', 'hdl', 'ldl', 'triglycerides', 'creatinine', 'egfr', 'hemoglobin', 'wbc_count', 'platelet_count', 'sodium', 'potassium', 'num_prior_admissions', 'length_of_stay_days', 'diagnosis_group', 'readmitted_30d']


class TabularStatistics(DFStatisticsCore):
    def __init__(self, data_root_dir: str):
        super().__init__()
        self.data_root_dir = data_root_dir
        self.data: Optional[Dict[str, pd.DataFrame]] = None

    def load_data(self, fl_ctx: FLContext) -> Dict[str, pd.DataFrame]:
        site_dir = Path(self.data_root_dir) / fl_ctx.get_identity_name()
        read = dict(header=None, names=COLUMNS) if COLUMNS else {}
        return {path.stem: pd.read_csv(path, **read) for path in sorted(site_dir.glob("*.csv"))}

    def initialize(self, fl_ctx: FLContext):
        self.data = self.load_data(fl_ctx)
PY

cat > job.py <<'PY'
import os

from client import TabularStatistics

from nvflare.recipe.fedstats import FedStatsRecipe
from nvflare.recipe.sim_env import SimEnv

sites = ["site-1", "site-2", "site-3"]
recipe = FedStatsRecipe(
    name="fedstats_tabular",
    stats_output_path="statistics/stats.json",
    sites=sites,
    statistic_configs={"count": {}, "sum": {}, "mean": {}, "stddev": {}, "histogram": {"*": {"bins": 10}}},
    stats_generator=TabularStatistics(data_root_dir=os.path.abspath(".")),
)
recipe.execute(SimEnv(clients=sites, workspace_root="/tmp/nvflare/simulation")).get_result()
PY

python job.py
