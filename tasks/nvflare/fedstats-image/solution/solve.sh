#!/bin/bash
# Reference solution for --agent oracle: image-intensity statistics over site-*/
# (the nvflare-fed-stats image client template, counting readable images only).
# Not shown to agents.
set -euo pipefail
cd /workspace/source

cat > client.py <<'PY'
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.statistics_spec import Bin, DataType, Feature, Histogram, HistogramType, Statistics

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class ImageIntensityStatistics(Statistics):
    def __init__(self, data_root_dir: str, dataset_name: str = "data"):
        super().__init__()
        self.data_root_dir = data_root_dir
        self.dataset_name = dataset_name
        self.image_paths: Optional[List[Path]] = None
        self.failed_paths: set = set()

    def initialize(self, fl_ctx: FLContext):
        site_dir = Path(self.data_root_dir) / fl_ctx.get_identity_name()
        self.image_paths = sorted(p for p in site_dir.iterdir() if p.name.lower().endswith(IMAGE_EXTENSIONS))
        for path in self.image_paths:
            try:
                self._load_image(path)
            except Exception:
                self.failed_paths.add(path)

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(path).convert("L"))

    def features(self) -> Dict[str, List[Feature]]:
        return {self.dataset_name: [Feature("intensity", DataType.FLOAT)]}

    def count(self, dataset_name: str, feature_name: str) -> int:
        # Readable images only; unreadable files are reported as failure_count.
        return len(self.image_paths) - len(self.failed_paths)

    def failure_count(self, dataset_name: str, feature_name: str) -> int:
        return len(self.failed_paths)

    def histogram(self, dataset_name, feature_name, num_of_bins, global_min_value, global_max_value) -> Histogram:
        totals = np.zeros((num_of_bins,), dtype=np.int64)
        edges = np.linspace(global_min_value, global_max_value, num_of_bins + 1)
        for path in self.image_paths:
            if path in self.failed_paths:
                continue
            counts, edges = np.histogram(
                self._load_image(path), bins=num_of_bins, range=(global_min_value, global_max_value)
            )
            totals += counts
        bins = [Bin(float(edges[i]), float(edges[i + 1]), int(totals[i])) for i in range(num_of_bins)]
        return Histogram(HistogramType.STANDARD, bins)
PY

cat > job.py <<'PY'
import os

from client import ImageIntensityStatistics

from nvflare.recipe.fedstats import FedStatsRecipe
from nvflare.recipe.sim_env import SimEnv

sites = ["site-1", "site-2", "site-3"]
recipe = FedStatsRecipe(
    name="fedstats_image",
    stats_output_path="statistics/image_stats.json",
    sites=sites,
    statistic_configs={"count": {}, "failure_count": {}, "histogram": {"*": {"bins": 10, "range": [0, 256]}}},
    stats_generator=ImageIntensityStatistics(data_root_dir=os.path.abspath(".")),
)
recipe.execute(SimEnv(clients=sites, workspace_root="/tmp/nvflare/simulation")).get_result()
PY

python job.py
