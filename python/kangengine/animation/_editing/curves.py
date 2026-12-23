"""Evaluate cubic Hermite segments in frame units for scalar and XYZ channels."""

from dataclasses import dataclass, replace

import numpy as np

from ..._core import _ke

INTERPOLATIONS = ("single", "linear", "step", "ease", "cubic")


class CubicCurve:
    """Interpolate sorted keys with flat endpoints and monotone interior tangents.

    Frames must increase strictly. Values have shape [keys] or [keys, components].
    Optional slopes use the same shape, in units per frame. None entries are automatic.
    """

    def __init__(self, frames, values, *, incoming=None, outgoing=None, connected=None):
        self.frames = np.asarray(frames)
        self.values = np.asarray(values, dtype=float)
        spans = np.diff(self.frames)
        self.connected = np.ones(len(spans), dtype=bool) if connected is None else np.asarray(connected)
        if np.any(spans <= 0):
            raise ValueError("Curve key times must increase")
        auto = np.zeros_like(self.values)
        if len(spans) > 1:
            # Weighted harmonic mean. A reversal or a hold has zero velocity.
            widths = spans if self.values.ndim == 1 else spans[:, None]
            rates = np.diff(self.values, axis=0) / widths
            rates[~self.connected] = 0
            left, right = rates[:-1], rates[1:]
            a, b = widths[:-1], widths[1:]
            np.divide(3 * (a + b) * left * right, (a + 2 * b) * right + (2 * a + b) * left,
                      out=auto[1:-1], where=left * right > 0)

        def resolve(slopes):
            if slopes is None:
                return auto
            slopes = np.asarray(slopes, dtype=float)
            return np.where(np.isnan(slopes), auto, slopes)

        self.incoming = resolve(incoming)
        self.outgoing = resolve(outgoing)

    def tangents(self, axis=None):
        """Return the visible (incoming, outgoing) slopes per frame for set_curve."""
        incoming = self.incoming if axis is None else self.incoming[:, axis]
        outgoing = self.outgoing if axis is None else self.outgoing[:, axis]
        result = {}
        for idx, frame in enumerate(self.frames):
            left = idx > 0 and self.connected[idx - 1]
            right = idx < len(self.connected) and self.connected[idx]
            if left or right:
                result[int(frame)] = (float(incoming[idx]) if left else None,
                                      float(outgoing[idx]) if right else None)
        return result

    def segment(self, idx, frames):
        """Sample the interval from key idx to idx + 1."""
        start, end = self.frames[idx:idx + 2]
        span = end - start
        t = (np.asarray(frames) - start) / span
        if self.values.ndim == 2:
            t = t[..., None]
        a, b = self.values[idx:idx + 2]
        # Hermite basis with derivatives expressed per frame, independent of duration.
        return (a + (b - a) * t * t * (3 - 2 * t)
                + span * t * (1 - t) * ((1 - t) * self.outgoing[idx] - t * self.incoming[idx + 1]))


def _spline(track, values):
    return CubicCurve(
        [key.frame for key in track], values,
        incoming=[key.in_slope for key in track],
        outgoing=[key.out_slope for key in track],
        connected=[key.interpolation == "cubic" for key in track[:-1]],
    )


def pose_spline(track):
    values = [key.value for key in track]
    if track[0].channel >= 0:
        # The graph shows local XYZ degrees. Unwrap before measuring angular slopes.
        values = np.unwrap(_ke.animation._curve_degrees(values).astype(float), period=360, axis=0)
    return _spline(track, values)


@dataclass(frozen=True)
class CurveKey:
    """One scalar condition. Slopes are in value units per frame."""

    frame: int
    value: float
    interpolation: str = "linear"
    in_slope: float | None = None
    out_slope: float | None = None


class ScalarCurve:
    """Overlay sparse keys on a sampled source. Use angular for local degrees."""

    def __init__(self, keys, *, angular=False):
        self.keys = tuple(sorted(keys, key=lambda key: key.frame))
        if any(key.interpolation not in INTERPOLATIONS for key in self.keys):
            raise ValueError("Unknown interpolation")
        self.angular = angular
        values = [key.value for key in self.keys]
        if angular and values:
            values = np.unwrap(values, period=360)
        self.spline = _spline(self.keys, values)

    def covers(self, frame):
        """Test whether this frame is a key or inside an interpolated interval."""
        pos = int(np.searchsorted(self.spline.frames, frame))
        return pos < len(self.keys) and (
            self.keys[pos].frame == frame or (pos > 0 and self.keys[pos - 1].interpolation != "single")
        )

    def _segment(self, idx, frames):
        a, b = self.keys[idx:idx + 2]
        if a.interpolation == "step":
            return a.value
        if a.interpolation == "cubic":
            return self.spline.segment(idx, frames)
        t = (frames - a.frame) / (b.frame - a.frame)
        if a.interpolation == "ease":
            t = t * t * (3 - 2 * t)
        left, right = self.spline.values[idx:idx + 2]
        return left + t * (right - left)

    def apply(self, samples):
        """Write into a floating-point frame array and return the covered frame mask."""
        if self.keys and (self.keys[0].frame < 0 or self.keys[-1].frame >= len(samples)):
            raise ValueError("Key outside clip")
        mask = np.zeros(len(samples), dtype=bool)
        for idx, key in enumerate(self.keys):
            start = key.frame
            samples[start] = key.value
            mask[start] = True
            if key.interpolation == "single" or idx + 1 == len(self.keys):
                continue
            end = self.keys[idx + 1].frame
            if end > start + 1:
                values = self._segment(idx, np.arange(start + 1, end))
                samples[start + 1:end] = (values + 180) % 360 - 180 if self.angular else values
                mask[start + 1:end] = True
        return mask

    def insert(self, frame, *, source_value=None):
        """Return the replacement keys for a shape-preserving insertion.

        In gaps supply the original sample. The new single-frame condition
        leaves intervening frames free. Merge returned keys by frame.
        """
        pos = int(np.searchsorted(self.spline.frames, frame))
        if pos < len(self.keys) and self.keys[pos].frame == frame:
            raise ValueError("This frame already has a key")
        left = self.keys[pos - 1] if pos else None
        if not left or pos == len(self.keys) or left.interpolation == "single":
            if source_value is None:
                raise ValueError("Provide the source value outside keyed intervals")
            added = CurveKey(frame, source_value, "single")
            if left and left.interpolation != "single":
                # The last key previously had no outgoing interval.
                return replace(left, interpolation="single"), added
            return (added,)

        idx = pos - 1
        value = float(self._segment(idx, frame))
        if self.angular and left.interpolation != "step":
            # A split must keep both subarcs on the same turn as the original.
            if max(abs(self.spline.values[idx:pos + 1] - value)) > 180:
                raise ValueError("Cannot split this angular overshoot without changing the curve")
            value = (value + 180) % 360 - 180
        if left.interpolation in ("linear", "step"):
            return (CurveKey(frame, value, left.interpolation),)

        # Ease is Hermite with zero endpoint derivatives. Freeze the neighbors'
        # outer auto handles too, since their secants change after subdivision.
        right = self.keys[pos]
        spline = self.spline
        start = end = 0.0
        if left.interpolation == "cubic":
            start, end = float(spline.outgoing[idx]), float(spline.incoming[pos])
        width = right.frame - left.frame
        t = (frame - left.frame) / width
        rate = (spline.values[pos] - spline.values[idx]) / width
        slope = float(6 * t * (1 - t) * rate + (1 - t) * (1 - 3 * t) * start + t * (3 * t - 2) * end)
        incoming, outgoing = left.in_slope, right.out_slope
        if idx and spline.connected[idx - 1]:
            incoming = float(spline.incoming[idx])
        if pos < len(spline.connected) and spline.connected[pos]:
            outgoing = float(spline.outgoing[pos])
        return (
            replace(left, interpolation="cubic", in_slope=incoming, out_slope=start),
            CurveKey(frame, value, "cubic", slope, slope),
            replace(right, in_slope=end, out_slope=outgoing),
        )


@dataclass(frozen=True)
class KeyTransform:
    """Scale around a pivot, then offset. Frames round to the nearest integer."""

    frame_offset: int = 0
    time_scale: float = 1.0
    value_offset: float = 0.0
    value_scale: float = 1.0

    def frame(self, frame, pivot):
        return round(pivot + (frame - pivot) * self.time_scale) + self.frame_offset

    def value(self, value, pivot):
        return pivot + (value - pivot) * self.value_scale + self.value_offset
