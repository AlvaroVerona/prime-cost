"""What does a wrong stock figure do to purchasing, in euros?

In the project's replay the ordering policy reads the true physical stock. A real bar orders on the stock it believes
it has, so here each order sees `true stock x (1 + error)` while consumption, expiry and waste keep using the truth.
Loss = physical waste + margin of lost sales, the same "leak" as the purchasing optimizer, against the same seeds
with no error. "all too high" is what unlogged waste does to a book stock.

Simplification: a random error is drawn afresh at every order; real count errors can persist until the next count.

Run after `make all`: `python experiments/cost_of_bad_stock.py`.
"""

import copy
import json
import pickle

import numpy as np
import pandas as pd

from prime_cost.config import OUTPUT_DIR, PROCESSED_DIR, load_settings
from prime_cost.optimization.purchasing import ForecastPolicy, newsvendor_z, replay, usage_rates
from prime_cost.simulation.inventory_engine import InventoryEngine

SEEDS = 20
SIZES = (0.10, 0.20, 0.30, 0.50)


class MisreadStockEngine(InventoryEngine):
    """Places orders on a wrong stock figure; everything physical still happens to the true stock."""

    kind, size, error_rng = "none", 0.0, None

    def _place_orders(self, date):
        true = self.stock
        if self.kind == "random":
            seen = {i: max(0.0, q * (1 + self.error_rng.normal(0, self.size))) for i, q in true.items()}
        else:
            sign = {"none": 0, "all too high": 1, "all too low": -1}[self.kind]
            seen = {i: q * (1 + sign * self.size) for i, q in true.items()}
        self.stock = seen
        try:
            super()._place_orders(date)
        finally:
            self.stock = true


def main():
    cfg = load_settings()["analysis"]["purchasing"]
    with (PROCESSED_DIR / "engine_snapshot.pkl").open("rb") as f:
        snap = pickle.load(f)
    engine, catalog, cal, start = snap["engine"], snap["catalog"], snap["cal"], snap["holdout_start"]
    hold = pd.read_parquet(PROCESSED_DIR / "holdout_desired_lines.parquet")
    lines = {d: g.reset_index(drop=True) for d, g in hold.groupby("date")}
    days = sorted(cal.loc[cal["date"] >= start, "date"])
    ev = pd.read_parquet(PROCESSED_DIR / "forecast_holdout.parquet")
    forecast = ForecastPolicy(ev[["origin", "date", "forecast"]], usage_rates(engine, cal, catalog, start),
                              cal.set_index("date")["covers"], float(np.std(ev["covers"] / ev["forecast"] - 1)),
                              newsvendor_z(engine, catalog, cfg["gross_margin_multiple"]),
                              catalog.ingredients.set_index("ingredient_id")["shelf_days"].to_dict())
    base_cost = catalog.recipes.merge(catalog.ingredients[["ingredient_id", "base_cost"]], on="ingredient_id")
    item_cost = base_cost.assign(c=base_cost["qty_gross"] * base_cost["base_cost"]).groupby("item_id")["c"].sum()
    items = catalog.items.set_index("item_id")
    margin = (items["base_price"] - item_cost.reindex(items.index).fillna(0.0)).to_dict()
    per_year = 313 / len(days)

    def leak(policy, kind, size, seed):
        eng = copy.copy(engine)
        eng.__class__ = MisreadStockEngine
        eng.kind, eng.size, eng.error_rng = kind, size, np.random.default_rng(5000 + seed)
        _, loss, _, so = replay(eng, policy, lines, days, seed=1000 + seed)
        lost = float((so["lost_qty"] * so["item_id"].map(margin)).sum()) if len(so) else 0.0
        return float(loss["cost"].sum()) if len(loss) else 0.0, lost

    rows = []
    published = json.loads((OUTPUT_DIR / "purchasing_summary.json").read_text())
    for name, key, policy in (("current rule", "baseline", engine.policy), ("forecast", "forecast", forecast)):
        clean = np.array([leak(policy, "none", 0.0, k) for k in range(SEEDS)])
        # with no error the replay must give the pipeline's own figure, or nothing below means anything
        assert abs(clean[: published["seeds"]].sum(axis=1).mean() - published[key]["leak"]) < 1.0, "replay differs"
        for kind in ("random", "all too high", "all too low"):
            for size in SIZES:
                extra = (np.array([leak(policy, kind, size, k) for k in range(SEEDS)]) - clean) * per_year
                total = extra.sum(axis=1)
                rows.append({"policy": name, "error": kind, "size": size, "extra_waste": extra[:, 0].mean(),
                             "extra_lost_margin": extra[:, 1].mean(), "extra_total": total.mean(),
                             "std_error": total.std(ddof=1) / np.sqrt(SEEDS)})
        print(f"{name}: leak with correct stock {clean.sum(axis=1).mean() * per_year:,.0f} EUR/year")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    main()
