"""Generation policy for finite and bounded continuous experiments."""

import argparse
import math
import random


def distribution(value):
    """Parse relative weights without changing the configured Quality rules."""
    weights = {}
    try:
        for item in value.split(','):
            variant, weight = item.upper().split(':')
            variant = variant.strip()
            weight = float(weight)
            if variant in weights or not variant or not math.isfinite(weight) or weight <= 0:
                raise ValueError
            weights[variant] = weight
        if not math.isfinite(sum(weights.values())):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected distinct TYPE:positive-weight pairs') from exc
    return weights


class Production:
    def __init__(self, args, sequence, outcomes):
        self.mode = getattr(args, 'production_mode', 'finite')
        self.duration = args.duration
        self.limit = args.products
        if self.mode == 'continuous':
            self.duration = args.generation_duration
            self.limit = args.max_products
        self.sequence = sequence
        self.outcomes = outcomes
        self.weights = getattr(args, 'product_distribution', None)
        self.seed = getattr(args, 'seed', 42)
        self.random = random.Random(self.seed)
        self.stopped_at = None
        self.observed_stop_at = None
        self.stop_reason = None
        self.drain_timeout = getattr(args, 'drain_timeout', 0)

    def stop(self, now, reason, *, boundary=None):
        if self.stopped_at is None:
            self.stopped_at = now if boundary is None else boundary
            self.observed_stop_at = now
            self.stop_reason = reason

    def boundary(self, now, count):
        if self.stopped_at is not None:
            return True
        if self.limit and count >= self.limit:
            self.stop(now, 'product_limit')
        elif self.duration and now >= self.duration:
            self.stop(now, 'generation_duration', boundary=self.duration)
        return self.stopped_at is not None

    def product(self, count):
        if self.weights:
            variant = self.random.choices(tuple(self.weights), weights=tuple(self.weights.values()))[0]
            return variant, self.outcomes[variant]
        return self.sequence[count % len(self.sequence)]
