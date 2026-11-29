"""Load the Marico synthetic workbook(s) into typed, indexed tables.

Tables are recognised by their COLUMNS, not by sheet names, because sheet
names in the supplied workbook are truncated (e.g. "Marico_Synthetic_Data(Retailer_").
Every *.xlsx / *.csv file in the data folder is scanned, so the data can arrive
as one workbook or as one file per table.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import openpyxl


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _pick(row: dict[str, Any], *aliases: str, contains: Iterable[str] = (), default: Any = None) -> Any:
    """Return the first non-empty value whose normalised column name matches an alias
    exactly, else the first column containing every token in `contains`."""
    for a in aliases:
        v = row.get(_norm(a))
        if v not in (None, ""):
            return v
    toks = [_norm(t) for t in contains]
    if toks:
        for k, v in row.items():
            if all(t in k for t in toks) and v not in (None, ""):
                return v
    return default


def _int(v: Any, default: int = 0) -> int:
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return default


def _date(v: Any) -> str:
    return v.strftime("%Y-%m-%d") if isinstance(v, datetime) else str(v or "")


def _float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


@dataclass
class Product:
    sku_id: str
    brand: str
    name: str
    pack_size: str
    category: str
    mrp: float
    billing_price: float
    selling_unit: str
    moq_units: int = 1

    @property
    def label(self) -> str:
        return f"{self.name} {self.pack_size}".strip()


@dataclass
class Retailer:
    retailer_id: str
    name: str
    owner: str
    city: str
    state: str
    language: str
    outlet_type: str
    segment: str
    distributor_id: str
    contact: str
    est_monthly_sales: float = 0.0
    # from Retailer_Preferences
    calling_window: str = ""
    preferred_brands: str = ""
    purchase_frequency_days: int = 30
    typical_order_value: float = 0.0
    cross_sell_opportunity: str = ""
    do_not_call: bool = False


@dataclass
class PurchaseRecord:
    retailer_id: str
    sku_id: str
    last_qty: int
    previous_qty: int
    avg_monthly_qty: float
    days_since_last_order: int
    order_date: str = ""


@dataclass
class StockRecord:
    distributor_id: str
    sku_id: str
    available: int
    status: str
    last_updated: str


@dataclass
class Scenario:
    scenario_id: str
    name: str
    setup: str
    expected: str
    pass_criteria: str


@dataclass
class DataStore:
    products: dict[str, Product] = field(default_factory=dict)
    retailers: dict[str, Retailer] = field(default_factory=dict)
    history: dict[str, list[PurchaseRecord]] = field(default_factory=dict)
    stock: dict[tuple[str, str], StockRecord] = field(default_factory=dict)
    scenarios: list[Scenario] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    # ---------- lookups ----------
    def stock_for(self, distributor_id: str, sku_id: str) -> StockRecord | None:
        return self.stock.get((distributor_id, sku_id))

    def history_for(self, retailer_id: str) -> list[PurchaseRecord]:
        return self.history.get(retailer_id, [])


# ---------------- reading raw tables ----------------

def _read_tables(folder: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    tables: list[tuple[str, list[dict[str, Any]]]] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == ".xlsx" and not path.name.startswith("~$"):
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            for ws in wb.worksheets:
                rows = list(ws.iter_rows(values_only=True))
                tables.append((f"{path.name}:{ws.title}", _rows_to_dicts(rows)))
        elif path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            tables.append((path.name, _rows_to_dicts(rows)))
    return tables


def _rows_to_dicts(rows: list[tuple]) -> list[dict[str, Any]]:
    # header = first row with >= 2 non-empty cells
    for i, r in enumerate(rows):
        if r and sum(1 for c in r if c not in (None, "")) >= 2:
            header = [_norm(c) for c in r]
            out = []
            for rr in rows[i + 1:]:
                if rr is None or all(c in (None, "") for c in rr):
                    continue
                out.append({header[j]: (rr[j] if j < len(rr) else None) for j in range(len(header)) if header[j]})
            return out
    return []


def _kind(cols: set[str]) -> str | None:
    if "scenarioid" in cols:
        return "scenarios"
    if any("availablestock" in c for c in cols):
        return "stock"
    if any("callingwindow" in c for c in cols) or "donotcallflag" in cols:
        return "preferences"
    if any("billingprice" in c for c in cols) or ("mrp" in cols or any(c.startswith("mrp") for c in cols)):
        return "products"
    if any("dayssincelast" in c for c in cols) or any("avgmonthly" in c or "averagemonthly" in c for c in cols):
        return "history"
    if "retailerid" in cols and "distributorid" in cols:
        return "retailers"
    if "readme" in cols or len(cols) <= 2:
        return "readme"
    return None


def load(folder: str | Path) -> DataStore:
    folder = Path(folder)
    ds = DataStore()
    prefs: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for name, rows in _read_tables(folder):
        if not rows:
            continue
        kind = _kind(set(rows[0].keys()))
        if kind is None:
            continue
        seen.add(kind)
        if kind == "products":
            for r in rows:
                sku = str(_pick(r, "SKU_ID", "SKU", "Product_ID", default="")).strip()
                if not sku:
                    continue
                ds.products[sku] = Product(
                    sku_id=sku,
                    brand=str(_pick(r, "Brand", default="")),
                    name=str(_pick(r, "Product_Name", "Product", "SKU_Name", "Description", default=sku)),
                    pack_size=str(_pick(r, "Pack_Size", "Pack", "Size", default="")),
                    category=str(_pick(r, "Category", default="")),
                    mrp=_float(_pick(r, "MRP_INR", "MRP", contains=("mrp",))),
                    billing_price=_float(_pick(r, "Distributor_Billing_Price_INR", contains=("billing",))),
                    selling_unit=str(_pick(r, "Selling_Unit", "Unit", default="piece")),
                    moq_units=_int(_pick(r, "MOQ_Units", "MOQ", contains=("moq",)), 1) or 1,
                )
        elif kind == "retailers":
            for r in rows:
                rid = str(_pick(r, "Retailer_ID", default="")).strip()
                if not rid:
                    continue
                ds.retailers[rid] = Retailer(
                    retailer_id=rid,
                    name=str(_pick(r, "Retailer_Name", "Store_Name", "Shop_Name", "Outlet_Name", contains=("name",), default=rid)),
                    owner=str(_pick(r, "Owner_Name", "Contact_Person", "Owner", default="")),
                    city=str(_pick(r, "City", default="")),
                    state=str(_pick(r, "State", default="")),
                    language=str(_pick(r, "Preferred_Language", "Language", default="")),
                    outlet_type=str(_pick(r, "Outlet_Type", default="")),
                    segment=str(_pick(r, "Retailer_Segment", "Segment", contains=("segment",), default="")),
                    distributor_id=str(_pick(r, "Distributor_ID", default="")),
                    contact=str(_pick(r, "Synthetic_Contact_ID", "Contact_Number", "Phone", "Mobile", contains=("contact",), default="")),
                    est_monthly_sales=_float(_pick(r, "Estimated_Monthly_Sales_INR", contains=("monthly", "sales"))),
                )
        elif kind == "preferences":
            for r in rows:
                rid = str(_pick(r, "Retailer_ID", default="")).strip()
                if rid:
                    prefs[rid] = r
        elif kind == "history":
            for r in rows:
                rid = str(_pick(r, "Retailer_ID", default="")).strip()
                sku = str(_pick(r, "SKU_ID", "SKU", default="")).strip()
                if not rid or not sku:
                    continue
                ds.history.setdefault(rid, []).append(PurchaseRecord(
                    retailer_id=rid, sku_id=sku,
                    last_qty=_int(_pick(r, "Last_Order_Quantity_Units", "Last_Order_Qty", contains=("last", "quantity")) or _pick(r, contains=("last", "qty"))),
                    previous_qty=_int(_pick(r, "Previous_Order_Quantity_Units", "Previous_Order_Qty", contains=("previous", "quantity")) or _pick(r, contains=("previous", "qty"))),
                    avg_monthly_qty=_float(_pick(r, "Average_Monthly_Quantity_Units", "Avg_Monthly_Qty", "Average_Monthly_Qty", contains=("monthly",))),
                    order_date=_date(_pick(r, "Order_Date", default="")),
                    days_since_last_order=_int(_pick(r, "Days_Since_Last_Order", contains=("days", "since"))),
                ))
        elif kind == "stock":
            for r in rows:
                did = str(_pick(r, "Distributor_ID", default="")).strip()
                sku = str(_pick(r, "SKU_ID", default="")).strip()
                lu = _pick(r, "Last_Updated", default="")
                ds.stock[(did, sku)] = StockRecord(
                    distributor_id=did, sku_id=sku,
                    available=_int(_pick(r, "Available_Stock_Units", contains=("available",))),
                    status=str(_pick(r, "Stock_Status", default="")),
                    last_updated=_date(lu),
                )
        elif kind == "scenarios":
            for r in rows:
                ds.scenarios.append(Scenario(
                    scenario_id=str(_pick(r, "Scenario_ID")), name=str(_pick(r, "Scenario_Name", default="")),
                    setup=str(_pick(r, "Retailer_Statement_or_Setup", contains=("setup",), default="")),
                    expected=str(_pick(r, "Expected_Agent_Behaviour", contains=("expected",), default="")),
                    pass_criteria=str(_pick(r, "Pass_Criteria", default="")),
                ))

    # merge preferences into retailer records (create stubs if master is missing)
    for rid, r in prefs.items():
        ret = ds.retailers.get(rid) or Retailer(rid, rid, "", "", "", "", "", "", "", "")
        ret.calling_window = str(_pick(r, "Preferred_Calling_Window", default=""))
        ret.language = ret.language or str(_pick(r, "Preferred_Language", default=""))
        ret.preferred_brands = str(_pick(r, "Preferred_Brands", default=""))
        ret.purchase_frequency_days = _int(_pick(r, "Purchase_Frequency_Days"), 30) or 30
        ret.typical_order_value = _float(_pick(r, "Typical_Order_Value_INR", contains=("typical",)))
        ret.cross_sell_opportunity = str(_pick(r, "Cross_Sell_Opportunity", default=""))
        ret.do_not_call = str(_pick(r, "Do_Not_Call_Flag", default="No")).strip().lower() in ("yes", "y", "true", "1")
        ds.retailers[rid] = ret

    ds.missing = [k for k in ("products", "retailers", "history", "stock", "preferences") if k not in seen]
    return ds
