
"""Logic-only test: simulated instant transport, no Nav2 yet."""

from pathlib import Path
from factory_core import FactoryCore

CONFIG = (
    Path(__file__).resolve().parents[2]
    / "config/factory_core.yaml"
)

factory = FactoryCore(CONFIG)

# Four product types from the report.
factory.create_product("A", "OK")
factory.create_product("B", "REWORK")
factory.create_product("C", "REJECTED")
factory.create_product("D", "OK")

# A completely new product variant.
factory.create_product(
    "E",
    "OK",
    {"assembly": 7, "quality": 5, "rework": 6}
)

# Simulated factory time, in seconds.
for _ in range(150):

    for product in factory.products.values():

        if product.state != "READY_FOR_PICKUP":
            continue

        # If no station is available, the product waits.
        if not factory.reserve_destination(product.product_id):
            continue

        # Simulated instant transport.
        # Later these calls will come from the AGV executor.
        factory.start_transport(product.product_id)
        factory.confirm_delivery(product.product_id)

    factory.advance_time(1)

    if all(
        product.state in ("COMPLETED", "REJECTED")
        for product in factory.products.values()
    ):
        break

print("\nFINAL RESULTS")

for product in factory.products.values():
    print(
        f"{product.product_id} ({product.variant}) "
        f"-> {product.state} at {product.location}"
    )

# Check expected outcomes.
assert [p.state for p in factory.products.values()] == [
    "COMPLETED",
    "COMPLETED",
    "REJECTED",
    "COMPLETED",
    "COMPLETED"
]

# All workstations must be released.
assert all(
    station.state == "AVAILABLE"
    for station in factory.stations.values()
)

print(
    "PASS: workflow, workstation release "
    "and new product variant"
)
