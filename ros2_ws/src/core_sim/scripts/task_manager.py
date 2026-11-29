
"""FIFO Transport Task Manager, independent of ROS and Nav2."""

from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class TransportTask:
    task_id: str
    product_id: str
    pickup: str
    destination: str
    state: str = "PENDING"
    agv_id: Optional[str] = None


class TaskManager:

    def __init__(self, factory, num_agvs=5):
        if num_agvs < 1:
            raise ValueError("num_agvs must be positive")

        self.factory = factory
        self.tasks = {}
        self.pending = deque()
        self.active_products = set()

        self.agvs = {
            f"agv_{i:02d}": None
            for i in range(1, num_agvs + 1)
        }

    def discover_tasks(self, pending_limit=0, products=None):
        """Create transport requests for ready products."""

        created = []
        for product in self.factory.products.values() if products is None else products:
            if pending_limit and len(self.pending) >= pending_limit:
                break

            if product.state != "READY_FOR_PICKUP":
                continue

            if product.product_id in self.active_products:
                continue

            # Wait if no suitable destination is available.
            if not self.factory.reserve_destination(
                product.product_id
            ):
                continue

            task_id = f"T{len(self.tasks) + 1:03d}"

            destination = (
                product.reserved_station_id
                or product.next_area
            )

            task = TransportTask(
                task_id=task_id,
                product_id=product.product_id,
                pickup=product.location,
                destination=destination,
            )

            self.tasks[task_id] = task
            self.pending.append(task_id)
            self.active_products.add(product.product_id)
            created.append(task_id)

            print(
                f"[TASK] {task_id}: "
                f"{task.pickup} -> {task.destination} "
                f"({task.product_id})"
            )
        return created

    def assign_available(self):
        """Assign pending tasks to idle AGVs using FIFO."""

        assignments = []

        for agv_id, current_task in self.agvs.items():

            if current_task is not None:
                continue

            if not self.pending:
                break

            task = self.assign_task(agv_id, self.pending[0])
            assignments.append((agv_id, task))

        return assignments

    def assign_task(self, agv_id, task_id, destination=None):
        """Assign a pending task selected by an executor."""
        if self.agvs[agv_id] is not None:
            raise RuntimeError(f"{agv_id} already has an active task")

        task = self.tasks[task_id]
        if task.state != "PENDING" or task.agv_id is not None or task_id not in self.pending:
            raise RuntimeError(f"{task_id} is not pending")

        if destination is not None and destination != task.destination:
            self.factory.move_destination_reservation(task.product_id, destination)
            task.destination = destination

        self.pending.remove(task_id)
        task.state = "ASSIGNED"
        task.agv_id = agv_id
        self.agvs[agv_id] = task_id
        print(f"[ALLOCATOR] {task_id} -> {agv_id}")
        return task

    def _get_task(self, agv_id, expected_state):
        task_id = self.agvs[agv_id]

        if task_id is None:
            raise RuntimeError(
                f"{agv_id} has no active task"
            )

        task = self.tasks[task_id]

        if task.state != expected_state:
            raise RuntimeError(
                f"{task_id}: expected {expected_state}, "
                f"got {task.state}"
            )

        return task

    def confirm_pickup(self, agv_id):
        """Confirm that an AGV collected the product."""

        task = self._get_task(agv_id, "ASSIGNED")

        self.factory.start_transport(task.product_id)
        task.state = "IN_TRANSIT"

        print(
            f"[PICKUP] {agv_id}: {task.product_id}"
        )

    def confirm_delivery(self, agv_id, task_id=None):
        """Confirm delivery and release the AGV."""

        if task_id is not None:
            task = self.tasks[task_id]
            if task.state == "COMPLETED" and task.agv_id == agv_id:
                return task
            if self.agvs[agv_id] != task_id:
                raise RuntimeError(f"{agv_id} does not own {task_id}")

        task = self._get_task(agv_id, "IN_TRANSIT")

        self.factory.confirm_delivery(task.product_id)

        task.state = "COMPLETED"
        self.agvs[agv_id] = None
        self.active_products.remove(task.product_id)

        print(
            f"[DELIVERY] {agv_id}: "
            f"{task.task_id} completed"
        )

        return task

    def retry_before_pickup(self, agv_id):
        """Requeue a task if pickup navigation fails."""

        task = self._get_task(agv_id, "ASSIGNED")

        task.state = "PENDING"
        task.agv_id = None

        self.agvs[agv_id] = None
        self.pending.appendleft(task.task_id)
