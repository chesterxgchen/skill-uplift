#!/bin/bash
# Reference solution for --agent oracle: a FedStatsRecipe job over data/site-*/patients.csv.
# Used to check that the verifier passes a correct result; not shown to agents.
set -euo pipefail
cd /workspace/source

cat > client.py <<'PY'
from typing import Dict, Optional

import pandas as pd

from nvflare.apis.fl_context import FLContext
from nvflare.app_opt.statistics.df.df_core_statistics import DFStatisticsCore


class TabularStatistics(DFStatisticsCore):
    def __init__(self, filename: str, data_root_dir: str):
        super().__init__()
        self.filename = filename
        self.data_root_dir = data_root_dir
        self.data: Optional[Dict[str, pd.DataFrame]] = None

    def load_data(self, fl_ctx: FLContext) -> Dict[str, pd.DataFrame]:
        site_name = fl_ctx.get_identity_name()
        return {"data": pd.read_csv(f"{self.data_root_dir}/{site_name}/{self.filename}")}

    def initialize(self, fl_ctx: FLContext):
        self.data = self.load_data(fl_ctx)
PY

cat > job.py <<'PY'
import os

from client import TabularStatistics

from nvflare.recipe.fedstats import FedStatsRecipe
from nvflare.recipe.sim_env import SimEnv

sites = ["site-1", "site-2"]
recipe = FedStatsRecipe(
    name="fedstats_tabular",
    stats_output_path="statistics/stats.json",
    sites=sites,
    statistic_configs={"count": {}, "sum": {}, "mean": {}, "stddev": {}, "histogram": {"*": {"bins": 10}}},
    stats_generator=TabularStatistics(filename="patients.csv", data_root_dir=os.path.abspath("data")),
)
recipe.execute(SimEnv(clients=sites, workspace_root="/tmp/nvflare/simulation")).get_result()
PY

python job.py
