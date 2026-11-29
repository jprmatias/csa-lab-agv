
"""Five-AGV logical test with nonzero transport times."""

from pathlib import Path
from factory_core import FactoryCore
from task_manager import TaskManager


CONFIG = (
    Path(__file__).resolve().parents[2]
    / "config/factory_core.yaml"
)

factory = FactoryCore(CONFIG)
manager = TaskManager(factory, num_agvs=5)

factory.create_product("A", "OK")
factory.create_product("B", "REWORK")
factory.create_product("C", "REJECTED")
factory.create_product("D", "OK")

factory.create_product(
    "E",
    "OK",
    {"assembly": 7, "quality": 5, "rework": 6}
)

# Simulated transport events.
# agv_id -> [next_event, event_time]
in_flight = {}

for step in range(300):

    # Create new tasks when products are ready.
    manager.discover_tasks()

    # Assign tasks to available AGVs.
    for agv_id, task in manager.assign_available():
        in_flight[agv_id] = [
            "pickup",
            factory.time + 2
        ]

    # Simulate AGV transport progress.
    for agv_id, (event, due) in list(in_flight.items()):

        if factory.time < due:
            continue

        if event == "pickup":

            manager.confirm_pickup(agv_id)

            in_flight[agv_id] = [
                "delivery",
                factory.time + 4
            ]

        else:

            manager.confirm_delivery(agv_id)
            del in_flight[agv_id]

    # Stop when all products finish.
    if all(
        product.state in ("COMPLETED", "REJECTED")
        for product in factory.products.values()
    ):
        break

    factory.advance_time(1)


print("\nFINAL RESULTS")

for product in factory.products.values():
    print(
        f"{product.product_id} ({product.variant}) "
        f"-> {product.state} at {product.location}"
    )

results = [
    product.state
    for product in factory.products.values()
]

assert results == [
    "COMPLETED",
    "COMPLETED",
    "REJECTED",
    "COMPLETED",
    "COMPLETED"
]

assert all(
    station.state == "AVAILABLE"
    for station in factory.stations.values()
)

assert all(
    task.state == "COMPLETED"
    for task in manager.tasks.values()
)

assert all(
    task_id is None
    for task_id in manager.agvs.values()
)

assert len(manager.tasks) == 17

print(
    f"\nPASS: {len(manager.tasks)} transport tasks, "
    "5 simulated AGVs, all products completed as expected"
)
