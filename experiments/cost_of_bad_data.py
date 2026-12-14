"""What does a wrong ingredient cost in the system do to the price decision, in euros?

Decision: raise by the tested percentage every dish that still gains under the pessimistic elasticity.
Error: the ingredient costs the system holds are off from the true agreed prices. The loss is the gain given up
(or destroyed) by the dishes decided differently, valued with the true costs under that same pessimistic elasticity.
The data is synthetic, so the true costs are known.

Run after `make all`: `python experiments/cost_of_bad_data.py`.
"""

import numpy as np
import pandas as pd

from prime_cost.analytics.facts import build_line_facts, load_tables
from prime_cost.config import OUTPUT_DIR, load_settings

DRAWS = 2000


def ingredient_costs(t, items, months):
    """Cost of the last `months` of sales, split by dish (rows) and ingredient (columns)."""
    lines = build_line_facts(t)
    lines = lines[lines["date"] > lines["date"].max() - pd.DateOffset(months=months)]
    sold = lines.pivot_table(index="date", columns="item_id", values="qty", aggfunc="sum", fill_value=0)
    price = t["cost_history"].pivot(index="date", columns="ingredient_id", values="agreed_price").loc[sold.index]
    recipe = t["recipes"].pivot_table(index="ingredient_id", columns="item_id", values="qty_gross", aggfunc="sum", fill_value=0.0)
    recipe = recipe.reindex(columns=items, fill_value=0.0)
    used = sold.reindex(columns=items, fill_value=0).T.to_numpy() @ price[recipe.index].to_numpy()  # dish x ingredient
    return used * recipe.T.to_numpy()


def main():
    cfg = load_settings()["analysis"]["menu"]
    change, e = cfg["price_change_tested"], cfg["elasticity_range"][0]
    scen = pd.read_csv(OUTPUT_DIR / "price_scenarios.csv")
    cost = ingredient_costs(load_tables(), scen["item_id"].tolist(), cfg["months"])
    units = scen["units_12m"].to_numpy(float)
    price = pd.read_csv(OUTPUT_DIR / "menu_engineering.csv").set_index("item_id").loc[scen["item_id"], "unit_price"].to_numpy()

    def gain(total_cost):
        c = total_cost / units
        return (price * (1 + change) - c) * units * (1 + change) ** e - (price - c) * units

    true_gain = gain(cost.sum(axis=1))
    # the rebuilt costs must reproduce the pipeline's own figures, or nothing below means anything
    assert np.allclose(true_gain, scen["gain_pessimistic"], rtol=1e-3, atol=1.0), "costs do not match the pipeline"
    best = true_gain > 0
    prize = true_gain[best].sum()
    print(f"dishes worth raising: {best.sum()} of {len(best)}, worth {prize:,.0f} EUR/year (pessimistic elasticity)")

    rng = np.random.default_rng(0)
    rows = []
    for size in (0.05, 0.10, 0.20, 0.30, 0.50):
        for kind in ("random", "all too low", "all too high"):
            losses, flips = [], []
            for _ in range(DRAWS if kind == "random" else 1):
                if kind == "random":
                    factor = 1 + rng.uniform(-size, size, cost.shape[1])
                else:
                    factor = np.full(cost.shape[1], 1 - size if kind == "all too low" else 1 + size)
                wrong = gain(cost @ factor) > 0
                flipped = wrong != best
                losses.append(np.abs(true_gain[flipped]).sum())
                flips.append(flipped.sum())
            rows.append({"error": kind, "size": size, "dishes_changed": float(np.mean(flips)),
                         "loss_mean": float(np.mean(losses)), "loss_p95": float(np.percentile(losses, 95)),
                         "loss_share_of_prize": float(np.mean(losses) / prize)})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))


if __name__ == "__main__":
    main()
