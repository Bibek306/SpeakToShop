import contextvars
import json
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from langchain_core.tools import tool

from db import get_conn, init_db
from rag import retriever

# Ensure tables exist and products are seeded on import
init_db()

_current_session = contextvars.ContextVar("session_id", default="default")
_carts = {}


def set_session(session_id: str):
    _current_session.set(session_id)


def _get_cart():
    session_id = _current_session.get()
    if session_id not in _carts:
        _carts[session_id] = {"items": [], "total": 0}
    return _carts[session_id]


def _row_to_product(row) -> dict:
    p = dict(row)
    p["sizes"] = json.loads(p["sizes"]) if p.get("sizes") else []
    p["in_stock"] = bool(p["in_stock"])
    return p


def _load_products():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM products").fetchall()
        return [_row_to_product(r) for r in rows]


def _load_orders():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM orders").fetchall()
        orders = []
        for r in rows:
            o = dict(r)
            o["items"] = json.loads(o["items"])
            orders.append(o)
        return orders


def _save_order(order: dict):
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO orders (order_id, items, total, status, timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                order["order_id"],
                json.dumps(order["items"]),
                order["total"],
                order["status"],
                order["timestamp"],
            ),
        )
        conn.commit()


def _update_order_status(order_id: str, status: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE orders SET status = ? WHERE LOWER(order_id) = LOWER(?)",
            (status, order_id),
        )
        conn.commit()


SIZE_ALIASES = {
    "extra small": "XS", "xsmall": "XS", "xs": "XS",
    "small": "S", "s": "S",
    "medium": "M", "med": "M", "m": "M",
    "large": "L", "l": "L",
    "extra large": "XL", "xlarge": "XL", "xl": "XL",
}


def _normalize_size(size: str) -> str:
    if not size:
        return size
    return SIZE_ALIASES.get(size.strip().lower(), size.upper())


@tool
def search_products(
    category: Optional[Literal["Clothing", "Accessories", "Home & Kitchen"]] = None,
    max_price: Optional[float] = None,
    color: Optional[str] = None,
    size: Optional[str] = None,
):
    """Search for products by category, price, color, and/or size."""
    products = _load_products()
    results = []
    for product in products:
        if not product.get("in_stock", True):
            continue
        if category and product["category"].lower() != category.lower():
            continue
        if max_price is not None and product["price"] > max_price:
            continue
        if color and (product["color"] or "").lower() != color.lower():
            continue
        if size:
            size = _normalize_size(size)
            sizes = product.get("sizes") or []
            if size.upper() not in [s.upper() for s in sizes]:
                continue
        results.append(product)
    return results


@tool
def get_product_specs(
    product_id: Optional[str] = None,
    product_name: Optional[str] = None,
):
    """Get full specification detail for one product, by id or by name."""
    products = _load_products()

    if product_id:
        for product in products:
            if product["id"].lower() == product_id.lower():
                return product
        return {"error": f"No product found with ID {product_id}"}

    if product_name:
        matches = [
            product
            for product in products
            if product_name.lower() in product["name"].lower()
        ]
        if len(matches) == 1:
            return matches[0]
        elif len(matches) > 1:
            return {
                "error": "ambiguous",
                "matches": [
                    {"id": product["id"], "name": product["name"]}
                    for product in matches
                ],
            }
        else:
            return {"error": f"No product found matching '{product_name}'"}
    return {
        "error": "Please provide either product_id or product_name to get product specifications."
    }


@tool
def faq_lookup(query: str):
    """
    Answer a policy question (refund, COD, shipping, exchange, cancellation,
    warranty, etc.) by retrieving relevant context from the FAQ knowledge base.
    """
    docs = retriever.invoke(query)
    if not docs:
        return {"error": "No relevant FAQ information found for this question."}
    context = "\n\n".join(doc.page_content for doc in docs)
    return {"context": context}


@tool
def add_to_cart(product_id: str, quantity: int = 1, size: Optional[str] = None):
    """Add a product to the cart. quantity is a delta (add N more), not an absolute target."""
    cart = _get_cart()
    products = _load_products()
    product = next((p for p in products if p["id"].lower() == product_id.lower()), None)

    if product is None:
        return {"success": False, "error": f"No product found with id {product_id}"}

    if not product.get("in_stock", True):
        return {"success": False, "error": f"{product['name']} is currently out of stock"}

    if size:
        size = _normalize_size(size)
        sizes = product.get("sizes") or []
        canonical = next((s for s in sizes if s.upper() == size.upper()), None)
        if canonical is None:
            return {"success": False, "error": f"{product['name']} is not available in size {size}"}
        size = canonical

    if quantity < 1:
        return {"success": False, "error": "Quantity must be at least 1"}

    existing = next(
        (
            item
            for item in cart["items"]
            if item["product_id"].lower() == product["id"].lower()
            and (item["size"] or "").upper() == (size or "").upper()
        ),
        None,
    )

    if existing:
        existing["quantity"] += quantity
    else:
        cart["items"].append(
            {
                "product_id": product["id"],
                "name": product["name"],
                "price": product["price"],
                "quantity": quantity,
                "size": size,
            }
        )

    cart["total"] = sum(item["price"] * item["quantity"] for item in cart["items"])
    return {"success": True, "cart": cart}


@tool
def view_cart():
    """View the current contents and total of the cart."""
    cart = _get_cart()
    if not cart["items"]:
        return {"empty": True, "message": "Your cart is empty."}
    return {"empty": False, "items": cart["items"], "total": cart["total"]}


@tool
def remove_from_cart(
    product_id: str,
    size: Optional[str] = None,
    quantity: Optional[int] = None,
):
    """Remove an item (or a quantity of it) from the cart."""
    cart = _get_cart()
    size = _normalize_size(size)
    existing = next(
        (
            item
            for item in cart["items"]
            if item["product_id"].lower() == product_id.lower()
            and (item["size"] or "").upper() == (size or "").upper()
        ),
        None,
    )

    if existing is None:
        return {
            "success": False,
            "error": f"No matching item in cart for product {product_id} (size {size})",
        }

    if quantity is None or quantity >= existing["quantity"]:
        cart["items"].remove(existing)
    else:
        existing["quantity"] -= quantity

    cart["total"] = sum(item["price"] * item["quantity"] for item in cart["items"])
    return {"success": True, "cart": cart}


@tool
def clear_cart():
    """Empty the entire cart."""
    cart = _get_cart()
    cart["items"] = []
    cart["total"] = 0
    return {"success": True, "cart": cart}


@tool
def place_order():
    """Place an order using the current cart contents. Fails if the cart is empty."""
    cart = _get_cart()
    if not cart["items"]:
        return {"success": False, "error": "Your cart is empty — nothing to order"}

    order_id = "ORD-" + uuid.uuid4().hex[:8].upper()
    order = {
        "order_id": order_id,
        "items": cart["items"],
        "total": cart["total"],
        "status": "placed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    _save_order(order)
    clear_cart.func()

    return {"success": True, "order": order}


@tool
def track_order(order_id: str):
    """Look up an order's current status by order ID."""
    orders = _load_orders()
    order = next((o for o in orders if o["order_id"].lower() == order_id.lower()), None)
    if order is None:
        return {"success": False, "error": f"No order found with id {order_id}"}
    return {"success": True, "order": order}


@tool
def cancel_order(order_id: str):
    """Cancel an order by ID. Fails if the order has already shipped."""
    orders = _load_orders()
    order = next((o for o in orders if o["order_id"].lower() == order_id.lower()), None)
    if order is None:
        return {"success": False, "error": f"No order found with id {order_id}"}
    if order["status"] == "shipped":
        return {
            "success": False,
            "error": f"Order {order_id} has already shipped and can't be cancelled",
        }
    order["status"] = "cancelled"
    _update_order_status(order["order_id"], "cancelled")
    return {"success": True, "order": order}


ALL_TOOLS = [
    search_products,
    get_product_specs,
    add_to_cart,
    view_cart,
    remove_from_cart,
    clear_cart,
    place_order,
    track_order,
    cancel_order,
    faq_lookup,
]

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


if __name__ == "__main__":
    print("tools.py loaded OK — no test calls running by default.")