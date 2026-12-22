"""Run an experiment in its own folder and reuse what is already there."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from amgm import config as amgm_config
from experiments.neural_SDE.gating_diagnostics.collection import write_manifest
from experiments.neural_SDE.gating_diagnostics.temporal import origin_seed
from experiments.research.data import load_panel, split, test_origins
from experiments.research.evaluation import METRICS, autocorrelations, evaluate
from experiments.research.generators import GENERATORS, Rollout, build

log = logging.getLogger(__name__)
ROOT = amgm_config.ws_dir / "neural_SDE" / "research"


def _git(*args):
    result = subprocess.run(["git", *args], cwd=amgm_config.project_root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


class Run:
    """Results of one ExperimentConfig in <root>/<name>/<config hash>/.

    Finished models and paths are reused. A changed setting changes the hash and so starts a new folder.
    """

    def __init__(self, cfg, panel=None, root=ROOT):
        unknown = set(cfg.generators) - set(GENERATORS)
        if unknown:
            raise ValueError(f"Unknown generators {sorted(unknown)}; choose from {sorted(GENERATORS)}")
        self.cfg = cfg
        self.panel = load_panel(cfg) if panel is None else panel
        self.origins = test_origins(self.panel, cfg)
        self.folder = Path(root) / cfg.name / cfg.key
        self._record()

    def _record(self):
        """Write config.json and manifest.json, or check that the folder belongs to the same data and code."""
        digest = hashlib.sha256(self.panel.prices.tobytes() + "".join(self.panel.dates).encode()).hexdigest()
        commit, path = _git("rev-parse", "HEAD"), self.folder / "manifest.json"
        changes = (_git("status", "--porcelain", "--untracked-files=no") or "").splitlines()
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["prices_sha256"] != digest:
                raise ValueError(f"The price data changed since {self.folder} was created; use a new folder")
            if saved["commit"] != commit:
                log.warning("Reusing results of commit %s; the code is now at %s", saved["commit"], commit)
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        write_manifest(self.folder / "config.json", self.cfg.to_dict())
        write_manifest(path, dict(
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"), commit=commit,
            uncommitted_changes=changes, prices_sha256=digest, trading_days=len(self.panel.dates),
            origins=[(origin.date, origin.future_end) for origin in self.origins],
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))

    def _path_file(self, generator, seed, origin):
        return self.folder / "paths" / generator / f"seed_{seed}" / f"{origin.date}.npz"

    def rollouts(self):
        """Train and sample everything that is missing. Returns self, so that calls can be chained."""
        train, validation = split(self.panel, self.cfg.periods)
        for name in self.cfg.generators:
            for seed in self.cfg.seeds:
                missing = [o for o in self.origins if not self._path_file(name, seed, o).exists()]
                if not missing:
                    continue
                generator = build(name, self.cfg, self.folder / "models" / name)
                generator.fit(train, validation, seed=seed)
                for origin in missing:
                    # The same seed for every generator, and a different one for every origin
                    noise = origin_seed(seed, "+".join(self.cfg.universe), origin.date)
                    rollout = generator.sample(origin.history, self.cfg.horizon, self.cfg.n_paths, seed=noise)
                    self._save(self._path_file(name, seed, origin), rollout)
                log.info("%s seed %s: %s origins", name, seed, len(missing))
        return self

    @staticmethod
    def _save(path, rollout):
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("wb") as stream:
            np.savez(stream, **{k: v.astype(np.float32) for k, v in rollout._asdict().items() if v is not None})
        os.replace(partial, path)  # an interrupted run never leaves half a file

    def load(self, generator, seed, origin):
        """The saved Rollout of one generator, seed and Origin."""
        with np.load(self._path_file(generator, seed, origin)) as saved:
            return Rollout(saved["prices"], saved["gates"] if "gates" in saved.files else None)

    def evaluate(self, metrics=tuple(METRICS)):
        """Compare the saved paths with the real ones; see evaluation.evaluate. Also written to metrics.csv."""
        table = evaluate(self, metrics)
        table.to_csv(self.folder / "metrics.csv", index=False)
        return table

    def autocorrelations(self):
        """The curves behind the acf_* metrics. Also written to autocorrelations.csv."""
        table = autocorrelations(self)
        table.to_csv(self.folder / "autocorrelations.csv", index=False)
        return table
