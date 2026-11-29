
"""Factory logic independent of ROS, Nav2, routing and task allocation."""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Optional
import yaml

PROCESS_AREAS = ("Assembly", "Quality", "Rework")
FINAL_AREAS = ("Dispatch", "Rejected")
QUALITY_RESULTS = ("OK", "REWORK", "REJECTED")


@dataclass
class Station:
    station_id: str
    area: str
    state: str = "AVAILABLE"
    product_id: Optional[str] = None
    finish_at: Optional[float] = None


@dataclass
class Product:
    product_id: str
    variant: str
    processing_times: dict
    quality_result: str
    location: str = "Warehouse"
    state: str = "READY_FOR_PICKUP"
    next_area: str = "Assembly"
    station_id: Optional[str] = None
    reserved_station_id: Optional[str] = None
    reworked: bool = False
    history: list = field(default_factory=list)


class FactoryCore:
    def __init__(self, config_path):
        config = yaml.safe_load(
            Path(config_path).read_text(encoding="utf-8")
        )

        self.catalogue = config["products"]
        self.stations = {}

        for area, count in config["stations"].items():
            if (
                area not in PROCESS_AREAS
                or not isinstance(count, int)
                or count < 1
            ):
                raise ValueError(
                    f"Invalid station configuration: {area}={count}"
                )

            for number in range(1, count + 1):
                station_id = f"{area}_{number:02d}"
                self.stations[station_id] = Station(
                    station_id, area
                )

        self.products = {}
        self.time = 0.0
        self.events = []

    def _log(self, message):
        line = f"[{self.time:05.1f}s] {message}"
        self.events.append(line)
        print(line)

    def _record(self, product, event, **details):
        product.history.append({"event": event, "sim_time_s": self.time, **details})

    def create_product(
        self, variant, quality_result="OK", processing_times=None
    ):
        quality_result = quality_result.upper()

        if quality_result not in QUALITY_RESULTS:
            raise ValueError(
                "quality_result must be OK, REWORK or REJECTED"
            )

        if processing_times is None:
            if variant not in self.catalogue:
                raise ValueError(
                    "Unknown variant: pass processing_times "
                    "for new products"
                )
            processing_times = self.catalogue[variant]

        times = dict(processing_times)

        if any(
            key not in times
            or not isinstance(times[key], (int, float))
            or not math.isfinite(times[key])
            or times[key] < 0
            for key in ("assembly", "quality", "rework")
        ):
            raise ValueError(
                "Invalid assembly/quality/rework processing times"
            )

        product_id = f"P{len(self.products) + 1:03d}"

        self.products[product_id] = Product(
            product_id, variant, times, quality_result
        )
        self._record(self.products[product_id], "created", location="Warehouse")

        self._log(
            f"{product_id} ({variant}) created at Warehouse"
        )

        return product_id

    def reserve_destination(self, product_id):
        product = self.products[product_id]

        if (
            product.state != "READY_FOR_PICKUP"
            or product.reserved_station_id
        ):
            return False

        # Dispatch and Rejected do not require processing stations.
        if product.next_area in FINAL_AREAS:
            return True

        for station in self.stations.values():
            if (
                station.area == product.next_area
                and station.state == "AVAILABLE"
            ):
                station.state = "RESERVED"
                station.product_id = product_id
                product.reserved_station_id = station.station_id
                self._record(product, "reserved", station=station.station_id)

                self._log(
                    f"{station.station_id} reserved for {product_id}"
                )
                return True

        # No destination available; product remains at source.
        return False

    def start_transport(self, product_id):
        product = self.products[product_id]

        if product.state != "READY_FOR_PICKUP":
            raise RuntimeError(
                f"{product_id}: not ready for pickup"
            )

        if (
            product.next_area in PROCESS_AREAS
            and not product.reserved_station_id
        ):
            raise RuntimeError(
                f"{product_id}: reserve destination before pickup"
            )

        # The source station is released only at pickup.
        if product.station_id:
            source = self.stations[product.station_id]

            if (
                source.state != "READY_FOR_PICKUP"
                or source.product_id != product_id
            ):
                raise RuntimeError(
                    "Source station is not ready to release product"
                )

            source.state = "AVAILABLE"
            source.product_id = None
            source.finish_at = None

        origin = product.location

        product.location = "In transport"
        product.station_id = None
        product.state = "IN_TRANSPORT"
        self._record(product, "picked_up", origin=origin, next_area=product.next_area)

        self._log(
            f"{product_id} picked up at {origin}, "
            f"destination {product.next_area}"
        )

    def destination_candidates(self, product_id):
        """Return the reserved destination, then free stations in the same area."""
        product = self.products[product_id]
        if product.next_area in FINAL_AREAS:
            return (product.next_area,)

        return (product.reserved_station_id, *(
            station.station_id for station in self.stations.values()
            if station.area == product.next_area and station.state == "AVAILABLE"
        ))

    def move_destination_reservation(self, product_id, destination, *, in_transport=False):
        """Swap a logical reservation, including an onboard product when its delivery is rerouted."""
        product = self.products[product_id]
        current = self.stations[product.reserved_station_id]
        replacement = self.stations[destination]
        expected = "IN_TRANSPORT" if in_transport else "READY_FOR_PICKUP"
        if (product.state != expected or current.state != "RESERVED"
                or current.product_id != product_id or replacement.state != "AVAILABLE"
                or replacement.area != product.next_area):
            raise RuntimeError(f"{product_id}: cannot move reservation to {destination}")

        current.state = "AVAILABLE"
        current.product_id = None
        replacement.state = "RESERVED"
        replacement.product_id = product_id
        product.reserved_station_id = destination
        self._record(product, "reservation_moved", previous_station=current.station_id,
                     station=destination)
        self._log(f"{product_id} reservation moved from {current.station_id} to {destination}")

    def strand_transport(self, product_id, agv_id):
        """Retain an onboard product and release its unused logical destination."""
        product = self.products[product_id]
        if product.state != "IN_TRANSPORT" or product.station_id is not None:
            raise RuntimeError(f"{product_id}: no onboard transport to strand")
        destination = product.reserved_station_id
        if destination:
            station = self.stations[destination]
            if station.state != "RESERVED" or station.product_id != product_id:
                raise RuntimeError(f"{product_id}: invalid destination ownership")
            station.state = "AVAILABLE"
            station.product_id = None
            station.finish_at = None
        product.reserved_station_id = None
        product.state = "STRANDED"
        product.location = agv_id
        self._record(product, "stranded", agv=agv_id, destination=destination)
        return destination

    def confirm_delivery(self, product_id):
        product = self.products[product_id]

        if product.state != "IN_TRANSPORT":
            raise RuntimeError(
                f"{product_id}: transport has not started"
            )

        area = product.next_area

        # Terminal destinations: no further processing.
        if area in FINAL_AREAS:
            product.location = area
            product.next_area = ""
            product.state = (
                "COMPLETED"
                if area == "Dispatch"
                else "REJECTED"
            )
            self._record(product, "terminal_delivery", area=area, state=product.state)

            self._log(
                f"{product_id} delivered to {area}: {product.state}"
            )
            return

        station = self.stations[
            product.reserved_station_id
        ]

        if (
            station.state != "RESERVED"
            or station.product_id != product_id
        ):
            raise RuntimeError(
                "Destination reservation not valid"
            )

        duration = product.processing_times[area.lower()]

        product.location = station.station_id
        product.station_id = station.station_id
        product.reserved_station_id = None
        product.next_area = ""
        product.state = "PROCESSING"

        station.state = "PROCESSING"
        station.finish_at = self.time + duration
        self._record(product, "processing_started", station=station.station_id,
                     duration_s=duration, finish_due_s=station.finish_at)

        self._log(
            f"{product_id} delivered to {station.station_id}; "
            f"processing {duration}s"
        )

    def advance_time(self, seconds=1.0):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Time must advance by a finite, non-negative duration")

        self.time += seconds

        for station in self.stations.values():
            if (
                station.state != "PROCESSING"
                or station.finish_at > self.time
            ):
                continue

            product = self.products[station.product_id]

            station.state = "READY_FOR_PICKUP"
            product.state = "READY_FOR_PICKUP"

            if station.area == "Assembly":
                product.next_area = "Quality"

            elif station.area == "Rework":
                product.reworked = True
                product.next_area = "Quality"

            elif station.area == "Quality":
                if (
                    product.reworked
                    or product.quality_result == "OK"
                ):
                    product.next_area = "Dispatch"

                elif product.quality_result == "REWORK":
                    product.next_area = "Rework"

                else:
                    product.next_area = "Rejected"

            self._record(product, "processing_finished", station=station.station_id,
                         finish_due_s=station.finish_at, next_area=product.next_area)
            if station.area == "Quality":
                self._record(product, "quality_decision", station=station.station_id,
                             after_rework=product.reworked, next_area=product.next_area)
            station.finish_at = None

            self._log(
                f"{product.product_id} finished {station.area}; "
                f"next: {product.next_area}"
            )
