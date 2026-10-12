"""Budget accounting. All numbers are read back from the database, never from model output."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .config import BudgetConfig
from .storage import Store


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    experiments: int  # exploratory/model-selection experiment records
    confirmatory: int
    runs_completed: int
    runs_failed: int
    compute_seconds: float
    gpu_hours: float
    llm_calls: int
    llm_input_tokens: int
    llm_output_tokens: int
    llm_cost_usd: float | None  # None when no price is configured

    @property
    def llm_tokens(self) -> int:
        return self.llm_input_tokens + self.llm_output_tokens


class Budget:
    def __init__(self, store: Store, cfg: BudgetConfig):
        self.store = store
        self.cfg = cfg

    def usage(self) -> Usage:
        exps = self.store.query("SELECT spec FROM experiments")
        purposes = [json.loads(r["spec"])["purpose"] for r in exps]
        runs = self.store.query("SELECT status, result FROM experiment_runs WHERE finalized=1")
        compute = gpu = 0.0
        for r in runs:
            res = json.loads(r["result"])
            compute += res.get("runtime_s", 0.0)
            if res.get("info", {}).get("gpu"):
                gpu += res.get("runtime_s", 0.0) / 3600
        llm = self.store.query(
            "SELECT COUNT(*) n, COALESCE(SUM(input_tokens),0) i, COALESCE(SUM(output_tokens),0) o, "
            "SUM(cost_usd) c, COUNT(cost_usd) priced FROM llm_usage"
        )[0]
        return Usage(
            experiments=sum(p != "confirmatory" for p in purposes),
            confirmatory=sum(p == "confirmatory" for p in purposes),
            runs_completed=sum(r["status"] == "completed" for r in runs),
            runs_failed=sum(r["status"] in ("failed", "timeout") for r in runs),
            compute_seconds=compute,
            gpu_hours=gpu,
            llm_calls=llm["n"],
            llm_input_tokens=llm["i"],
            llm_output_tokens=llm["o"],
            llm_cost_usd=llm["c"] if llm["priced"] == llm["n"] and llm["n"] else (0.0 if not llm["n"] else None),
        )

    def llm_exhausted(self) -> str | None:
        u = self.usage()
        if u.llm_tokens >= self.cfg.max_llm_tokens:
            return f"LLM token budget exhausted ({u.llm_tokens}/{self.cfg.max_llm_tokens})"
        if u.llm_cost_usd is not None and u.llm_cost_usd >= self.cfg.max_llm_cost_usd:
            return f"LLM cost budget exhausted (${u.llm_cost_usd:.2f}/${self.cfg.max_llm_cost_usd:.2f})"
        return None

    def check_llm(self) -> None:
        if reason := self.llm_exhausted():
            raise BudgetExceeded(reason)

    def experiments_remaining(self) -> int:
        return max(0, self.cfg.max_experiments - self.usage().experiments)

    def compute_stop_reasons(self) -> list[str]:
        u = self.usage()
        out = []
        if u.experiments >= self.cfg.max_experiments:
            out.append(f"maximum experiments reached ({u.experiments}/{self.cfg.max_experiments})")
        if u.compute_seconds >= self.cfg.max_compute_seconds:
            out.append(f"compute budget exceeded ({u.compute_seconds:.0f}s/{self.cfg.max_compute_seconds:.0f}s)")
        if self.cfg.max_gpu_hours and u.gpu_hours >= self.cfg.max_gpu_hours:
            out.append(f"GPU budget exceeded ({u.gpu_hours:.2f}h/{self.cfg.max_gpu_hours:.2f}h)")
        if reason := self.llm_exhausted():
            out.append(reason)
        return out
