"""Product search, pack-size parsing and unit conversion.

All unit logic is deterministic: the language model may *propose* a quantity and
unit, but only this module decides how many selling units that is. When a
conversion is not defined by the data (e.g. "boxes" with no case size), the
result is "needs clarification" rather than a guess (scenario CS07).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import DataStore, Product

_VOLUME = {"ml": 1, "l": 1000, "ltr": 1000, "litre": 1000, "liter": 1000, "litres": 1000, "liters": 1000,
           "g": 1, "gm": 1, "gms": 1, "gram": 1, "grams": 1, "kg": 1000, "kgs": 1000, "kilo": 1000}
_BASE = {"ml": "ml", "l": "ml", "ltr": "ml", "litre": "ml", "liter": "ml", "litres": "ml", "liters": "ml",
         "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g", "kg": "g", "kgs": "g", "kilo": "g"}

PIECE_UNITS = {"piece", "pieces", "pc", "pcs", "unit", "units", "bottle", "bottles", "pack", "packs",
               "packet", "packets", "pouch", "pouches", "jar", "jars", "tin", "tins", "nos", "no", "number"}
DOZEN_UNITS = {"dozen", "dozens", "darjan", "doz"}
# Case/box sizes are NOT in the supplied data, so these always need clarification.
CASE_UNITS = {"box", "boxes", "case", "cases", "carton", "cartons", "peti", "crate", "crates", "outer", "outers"}


def parse_pack(pack: str) -> tuple[float, str] | None:
    """'500 ml' -> (500, 'ml'); '1 L' -> (1000, 'ml'); '1kg' -> (1000, 'g')."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]+)", pack or "")
    if not m:
        return None
    unit = m.group(2).lower()
    if unit not in _VOLUME:
        return None
    return float(m.group(1)) * _VOLUME[unit], _BASE[unit]


@dataclass
class UnitResult:
    ok: bool
    pieces: int = 0
    message: str = ""


def to_pieces(product: Product, quantity: float, unit: str) -> UnitResult:
    """Convert a spoken quantity + unit into selling units of this SKU."""
    u = (unit or "piece").strip().lower().rstrip(".")
    if quantity is None or quantity <= 0:
        return UnitResult(False, message="Quantity must be a positive number. Ask the retailer for an exact count.")
    if u in PIECE_UNITS or u == (product.selling_unit or "").lower():
        if quantity != int(quantity):
            return UnitResult(False, message="Fractional pieces are not possible. Ask for a whole number.")
        return UnitResult(True, int(quantity))
    if u in DOZEN_UNITS:
        return UnitResult(True, int(round(quantity * 12)), f"{quantity:g} dozen = {int(round(quantity * 12))} pieces")
    if u in CASE_UNITS:
        return UnitResult(False, message=(
            f"No case/box size is defined for {product.label}. Do NOT guess. Ask the retailer how many "
            f"pieces ({product.selling_unit or 'units'}) they want."))
    if u in _VOLUME:
        pack = parse_pack(product.pack_size)
        if not pack or pack[1] != _BASE[u]:
            return UnitResult(False, message=f"Cannot convert {unit} for {product.label}. Ask for the number of pieces.")
        total = quantity * _VOLUME[u]
        pieces = total / pack[0]
        if abs(pieces - round(pieces)) > 1e-6:
            return UnitResult(False, message=(
                f"{quantity:g} {unit} is not a whole number of {product.pack_size} packs "
                f"({pieces:.2f}). Ask the retailer to confirm the number of pieces."))
        return UnitResult(True, int(round(pieces)), f"{quantity:g} {unit} = {int(round(pieces))} x {product.pack_size}")
    return UnitResult(False, message=f"Unknown unit '{unit}'. Confirm the quantity in pieces.")


_STOP = {"the", "a", "of", "and", "ka", "ke", "ki", "wala", "wali", "bottle", "pack", "oil"}
_SIZE_WORDS = {"small", "chhota", "chota", "big", "bada", "large", "medium"}


def _tokens(s: str) -> list[str]:
    s = s.lower().replace("&", " ")
    s = re.sub(r"(\d)\s+(ml|l|ltr|g|gm|kg)\b", r"\1\2", s)
    return [t for t in re.split(r"[^a-z0-9.]+", s) if t and t not in _STOP]


def _pack_token(p: Product) -> str:
    pk = parse_pack(p.pack_size)
    if not pk:
        return _tokens(p.pack_size)[0] if _tokens(p.pack_size) else ""
    return f"{int(pk[0])}{pk[1]}"


def search(ds: DataStore, query: str, limit: int = 6) -> dict:
    """Score products against a free-text query. Returns candidates and whether
    the match is ambiguous (several SKUs share the best score)."""
    q = _tokens(query)
    q_norm = []
    for t in q:  # normalise '1l' -> '1000ml', '1kg' -> '1000g'
        pk = parse_pack(t)
        q_norm.append(f"{int(pk[0])}{pk[1]}" if pk else t)
    size_word = any(t in _SIZE_WORDS for t in q_norm)
    scored = []
    for p in ds.products.values():
        hay = set(_tokens(f"{p.brand} {p.name} {p.category}")) | {_pack_token(p)}
        score = 0.0
        for t in q_norm:
            if t in hay:
                score += 2 if t == _pack_token(p) else 1
            elif any(h.startswith(t) or t.startswith(h) for h in hay if len(h) > 3 and len(t) > 3):
                score += 0.5
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: (-x[0], x[1].sku_id))
    if not scored:
        return {"matches": [], "ambiguous": False}
    best = scored[0][0]
    top = [p for s, p in scored if s == best]
    has_pack = any(t == _pack_token(p) for t in q_norm for p in top)
    ambiguous = len(top) > 1 or (size_word and not has_pack and len({_pack_token(p) for s, p in scored if s >= best - 0.5}) > 1)
    if size_word and not has_pack:
        top = [p for s, p in scored if s >= best - 0.5]
    return {"matches": top[:limit] if ambiguous else top[:1], "ambiguous": ambiguous}
