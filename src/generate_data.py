from pathlib import Path
import numpy as np
import pandas as pd


def generate_cargolink_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    account_id = [f"CL-{10000 + i}" for i in range(n_rows)]

    tenure_months = np.clip(
        rng.gamma(shape=2.4, scale=9.0, size=n_rows).round(1), 1.0, 72.0
    )

    contract_type = rng.choice(
        ["spot", "monthly_retainer", "annual_contract"],
        size=n_rows,
        p=[0.45, 0.35, 0.20],
    )
    region = rng.choice(["north", "central", "south", "east", "west"], size=n_rows)
    active_lanes = np.clip(rng.poisson(lam=3.5, size=n_rows) + 1, 1, 25)

    base_bookings = np.where(
        contract_type == "annual_contract",
        rng.gamma(shape=4.0, scale=4.5, size=n_rows),
        np.where(
            contract_type == "monthly_retainer",
            rng.gamma(shape=3.0, scale=3.2, size=n_rows),
            rng.gamma(shape=1.8, scale=2.2, size=n_rows),
        ),
    )
    monthly_bookings = np.clip(np.round(base_bookings, 1), 0.5, 80.0)

    avg_shipment_value = np.clip(
        rng.lognormal(mean=7.3, sigma=0.55, size=n_rows), 400.0, 15000.0
    )
    monthly_revenue = np.round(monthly_bookings * avg_shipment_value, 2)

    recency_scale = np.clip(45.0 / np.sqrt(monthly_bookings), 3.0, 60.0)
    days_since_last_booking = np.clip(
        rng.exponential(scale=recency_scale).round().astype(int), 0, 180
    )

    support_tickets_90d = rng.poisson(
        lam=np.where(contract_type == "spot", 1.4, 2.1), size=n_rows
    )
    on_time_delivery_rate = np.clip(
        rng.normal(loc=0.91, scale=0.07, size=n_rows), 0.55, 0.999
    ).round(3)
    overdue_invoice_days = np.clip(
        rng.exponential(scale=6.0, size=n_rows) * (rng.random(n_rows) < 0.35),
        0,
        90,
    ).round().astype(int)

    risk_logit = (
        -1.65
        + 0.032 * days_since_last_booking
        + 0.24 * support_tickets_90d
        - 0.045 * monthly_bookings
        - 3.2 * (on_time_delivery_rate - 0.90)
        + 0.022 * overdue_invoice_days
        + np.where(
            contract_type == "spot",
            0.35,
            np.where(contract_type == "annual_contract", -0.45, 0.0),
        )
        + rng.normal(loc=0.0, scale=0.55, size=n_rows)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    churned = (rng.random(n_rows) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "account_id": account_id,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "region": region,
            "active_lanes": active_lanes,
            "monthly_bookings": monthly_bookings,
            "monthly_revenue": monthly_revenue,
            "days_since_last_booking": days_since_last_booking,
            "support_tickets_90d": support_tickets_90d,
            "on_time_delivery_rate": on_time_delivery_rate,
            "overdue_invoice_days": overdue_invoice_days,
            "churned": churned,
        }
    )


def main() -> None:
    output_path = Path("data/raw/cargolink_accounts.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_cargolink_data(n_rows=2000, seed=42)
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} rows and {df.shape[1]} columns to {output_path}")
    print(f"Overall churn rate: {df['churned'].mean():.2%}")


if __name__ == "__main__":
    main()