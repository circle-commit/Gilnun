"""Walking speed from the phone's own motion (port of WalkingSpeedEstimator.swift; keep identical).

Fed with vertical user acceleration (userAcceleration projected on gravity, in g), it counts steps
as peaks and turns the step rate into a speed with a fixed, deliberately short 0.55 m step.
"""

from __future__ import annotations

import math

# Short on purpose: a cautious walker with a cane steps about 0.5 m; reading the speed too high
# would take real movers for things the user walks toward, too low only keeps today's flags.
STEP_LENGTH = 0.55
PEAK_THRESHOLD = 0.05
REARM_THRESHOLD = 0.02
MIN_STEP_INTERVAL = 0.3
MAX_STEP_INTERVAL = 1.2
MAX_SPEED = 2.0
MAX_INTERVAL_SPREAD = 1.3


class WalkingSpeedEstimator:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._samples: list[tuple[float, float]] = []
        self._steps: list[float] = []
        self._armed = True
        self.has_data = False

    def add_motion(self, time: float, user_acceleration, gravity) -> None:
        gx, gy, gz = gravity
        length = math.sqrt(gx * gx + gy * gy + gz * gz)
        if length <= 0.1:
            return
        ax, ay, az = user_acceleration
        self.add(time, -(ax * gx + ay * gy + az * gz) / length)

    def add(self, time: float, value: float) -> None:
        self.has_data = True
        if self._samples and time <= self._samples[-1][0]:
            return
        self._samples.append((time, value))
        del self._samples[:-3]
        if value < -REARM_THRESHOLD:
            self._armed = True
        if len(self._samples) != 3:
            return
        (ta, a), (tb, b), (tc, c) = self._samples
        if not (self._armed and b > PEAK_THRESHOLD and b > a and b >= c):
            return
        curvature = a - 2 * b + c
        step = (tc - ta) / 2
        offset = max(-0.5, min(0.5, 0.5 * (a - c) / curvature)) if curvature < 0 else 0.0
        peak = tb + offset * step
        if self._steps and peak - self._steps[-1] < MIN_STEP_INTERVAL:
            return
        self._steps.append(peak)
        del self._steps[:-6]
        self._armed = False

    def speed(self, now: float) -> float | None:
        """Walking speed in m/s at now; 0 standing, None without motion data or when the peaks
        come at an uneven rhythm."""

        if not self.has_data:
            return None
        if not self._steps or now - self._steps[-1] > MAX_STEP_INTERVAL:
            return 0.0
        intervals = []
        index = len(self._steps) - 1
        while index > 0 and len(intervals) < 4:
            interval = self._steps[index] - self._steps[index - 1]
            if interval > MAX_STEP_INTERVAL:
                break
            intervals.append(interval)
            index -= 1
        if len(intervals) < 2:
            return 0.0
        # Steps come at a steady rhythm; uneven peaks are vibration (a bus floor) or fidgeting.
        if max(intervals) > MAX_INTERVAL_SPREAD * min(intervals):
            return None
        ordered = sorted(intervals)
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 == 1 else (ordered[middle - 1] + ordered[middle]) / 2
        return min(MAX_SPEED, STEP_LENGTH / median)
