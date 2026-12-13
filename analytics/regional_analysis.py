"""Regional CSV loading, cleaning and exploratory analysis."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import pandas as pd

# 1. Load source CSV (cache invalidates when file changes).
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "DataCoSupplyChainDataset.csv"
REQUIRED_COLUMNS = ['Order Id', 'Order Region', 'Order State', 'Order City', 'order date (DateOrders)', 'Delivery Status', 'Late_delivery_risk', 'Days for shipping (real)', 'Days for shipment (scheduled)', 'Shipping Mode']
SENSITIVE_CUSTOMER_FIELDS = ['Customer Email', 'Customer Password', 'Customer Fname', 'Customer Lname', 'Customer Street', 'Customer Zipcode']

@lru_cache(maxsize=1)
def _read_csv(path, modified_ns, size):
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", low_memory=False)

def load_regional_data():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    stat = DATA_PATH.stat()
    return _read_csv(DATA_PATH, stat.st_mtime_ns, stat.st_size).copy()

# 2. Data cleaning

import pandas as pd



def clean_regional_risk_data(df: pd.DataFrame, remove_pii: bool = True) -> pd.DataFrame:
    """Clean the DataCo supply chain dataset.

    Parameters:
        df (pd.DataFrame): Raw DataCo supply chain records.
        remove_pii (bool): If True, strips personal customer identifiers (passwords, emails, etc.).

    Returns:
        pd.DataFrame: A cleaned DataFrame with standardized types and no PII.
    """
    if df.empty:
        return df.copy()

    cleaned = df.copy()

    # Step 1: Remove exact duplicate rows across all columns.
    cleaned = cleaned.drop_duplicates()

    # Step 2: Remove customer PII to comply with privacy best practices.
    if remove_pii:
        pii_cols = [col for col in SENSITIVE_CUSTOMER_FIELDS if col in cleaned.columns]
        if pii_cols:
            cleaned = cleaned.drop(columns=pii_cols)

    # Step 3: Drop 'Product Description' because it contains 100% missing values in raw DataCo.
    if "Product Description" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Product Description"])

    # Step 4: Parse date strings into standard datetime objects (coercing bad entries to NaT).
    date_cols = ["order date (DateOrders)", "shipping date (DateOrders)"]
    for col in date_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")

    # Step 5: Trim leading/trailing whitespace from categorical text columns.
    str_cols = [
        "Order Region", "Order State", "Order City", "Order Country",
        "Delivery Status", "Shipping Mode", "Order Status", "Market",
        "Customer Segment", "Category Name", "Department Name",
    ]
    for col in str_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Step 6: Convert operational and financial fields to numeric values.
    num_cols = [
        "Days for shipping (real)", "Days for shipment (scheduled)",
        "Late_delivery_risk", "Order Item Quantity", "Order Item Total",
        "Order Profit Per Order", "Sales", "Benefit per order",
        "Order Item Discount", "Order Item Discount Rate", "Order Item Product Price",
    ]
    for col in num_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    return cleaned


def aggregate_orders_level(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate item-level DataCo records into one record per unique Order Id.

    The original dataset records each line-item as a separate row. Training a
    risk model at the item level would cause data leakage between items of the
    same order. This function summarizes line-items into order-level metrics:
    - Sums item quantities to compute Total_Units.
    - Sums item totals to compute Total_Order_Value.
    - Counts items to compute Line_Items.

    Parameters:
        df (pd.DataFrame): Item-level DataCo DataFrame.

    Returns:
        pd.DataFrame: Order-level aggregated DataFrame (one row per Order Id).
    """
    if df.empty or "Order Id" not in df.columns:
        return pd.DataFrame()

    # Select order-level categorical and operational fields that remain constant per order.
    safe_first_fields = [
        "Order Region", "Order State", "Order City", "Order Country",
        "Market", "Customer Segment", "Delivery Status", "Late_delivery_risk",
        "Days for shipping (real)", "Days for shipment (scheduled)",
        "Shipping Mode", "Order Status", "order date (DateOrders)", "shipping date (DateOrders)",
    ]
    available_first = [c for c in safe_first_fields if c in df.columns]

    # Build aggregation dictionary: take first entry for order metadata, sum/count line-items.
    agg_dict: dict = {c: "first" for c in available_first}
    if "Order Item Id" in df.columns:
        agg_dict["Order Item Id"] = "count"
    if "Order Item Quantity" in df.columns:
        agg_dict["Order Item Quantity"] = "sum"
    if "Order Item Total" in df.columns:
        agg_dict["Order Item Total"] = "sum"

    orders = df.groupby("Order Id", as_index=False, sort=False).agg(agg_dict)

    # Rename aggregated columns to friendly, intuitive names.
    renames = {
        "Order Item Id": "Line_Items",
        "Order Item Quantity": "Total_Units",
        "Order Item Total": "Total_Order_Value",
        "order date (DateOrders)": "Order_Date",
        "shipping date (DateOrders)": "Shipping_Date",
    }
    orders = orders.rename(columns=renames)

    # Calculate actual shipping delay if both real and scheduled shipping days are present.
    if "Days for shipping (real)" in orders and "Days for shipment (scheduled)" in orders:
        orders["Shipping_Difference_Days"] = (
            orders["Days for shipping (real)"] - orders["Days for shipment (scheduled)"]
        )

    return orders

# 3. Exploratory analysis

import pandas as pd



def get_regional_summary(df: pd.DataFrame) -> dict:
    """Generate summary statistics for regional delivery risk.

    Accepts item-level or order-level dataframe.
    """
    if df.empty:
        return {
            "total_records": 0,
            "total_orders": 0,
            "late_delivery_rate": 0.0,
            "delivery_status_breakdown": {},
            "shipping_mode_breakdown": {},
            "regional_performance": [],
        }

    # If item-level, group to order-level for accurate order counts
    if "Order Id" in df.columns and len(df) > df["Order Id"].nunique():
        order_df = aggregate_orders_level(df)
    else:
        order_df = df

    total_records = len(df)
    total_orders = len(order_df)

    late_count = 0
    late_rate = 0.0
    if "Late_delivery_risk" in order_df.columns:
        late_count = int((order_df["Late_delivery_risk"] == 1).sum())
        late_rate = float(late_count / total_orders) if total_orders > 0 else 0.0

    status_breakdown = {}
    if "Delivery Status" in order_df.columns:
        status_breakdown = order_df["Delivery Status"].value_counts().to_dict()

    shipping_modes = {}
    if "Shipping Mode" in order_df.columns:
        shipping_modes = order_df["Shipping Mode"].value_counts().to_dict()

    regional_perf = []
    if "Order Region" in order_df.columns:
        grouped = order_df.groupby("Order Region")
        for region, group in grouped:
            reg_orders = len(group)
            reg_late = int((group["Late_delivery_risk"] == 1).sum()) if "Late_delivery_risk" in group else 0
            reg_late_pct = round((reg_late / reg_orders) * 100, 2) if reg_orders > 0 else 0.0

            avg_real = float(group["Days for shipping (real)"].mean()) if "Days for shipping (real)" in group else None
            avg_sched = float(group["Days for shipment (scheduled)"].mean()) if "Days for shipment (scheduled)" in group else None

            regional_perf.append({
                "region": str(region),
                "orders": reg_orders,
                "late_orders": reg_late,
                "late_percentage": reg_late_pct,
                "avg_real_days": round(avg_real, 2) if avg_real is not None else None,
                "avg_scheduled_days": round(avg_sched, 2) if avg_sched is not None else None,
            })
        regional_perf.sort(key=lambda x: x["late_percentage"], reverse=True)

    return {
        "total_records": total_records,
        "total_orders": total_orders,
        "late_orders": late_count,
        "late_delivery_rate": round(late_rate, 4),
        "late_delivery_pct": round(late_rate * 100, 2),
        "delivery_status_breakdown": status_breakdown,
        "shipping_mode_breakdown": shipping_modes,
        "regional_performance": regional_perf,
    }


def filter_orders(
    df: pd.DataFrame,
    region: str | None = None,
    state: str | None = None,
    city: str | None = None,
    shipping_mode: str | None = None,
    delivery_status: str | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter order-level or item-level DataFrame by valid source criteria."""
    if df.empty:
        return df.copy()

    filtered = df.copy()

    if region and region != "All" and "Order Region" in filtered.columns:
        filtered = filtered[filtered["Order Region"].astype(str) == str(region)]

    if state and state != "All" and "Order State" in filtered.columns:
        filtered = filtered[filtered["Order State"].astype(str) == str(state)]

    if city and city != "All" and "Order City" in filtered.columns:
        filtered = filtered[filtered["Order City"].astype(str) == str(city)]

    if shipping_mode and shipping_mode != "All" and "Shipping Mode" in filtered.columns:
        filtered = filtered[filtered["Shipping Mode"].astype(str) == str(shipping_mode)]

    if delivery_status and delivery_status != "All" and "Delivery Status" in filtered.columns:
        filtered = filtered[filtered["Delivery Status"].astype(str) == str(delivery_status)]

    date_col = "Order_Date" if "Order_Date" in filtered.columns else "order date (DateOrders)"
    if date_col in filtered.columns:
        if start_date:
            filtered = filtered[pd.to_datetime(filtered[date_col], errors="coerce") >= pd.to_datetime(start_date)]
        if end_date:
            filtered = filtered[pd.to_datetime(filtered[date_col], errors="coerce") <= pd.to_datetime(end_date)]

    return filtered
