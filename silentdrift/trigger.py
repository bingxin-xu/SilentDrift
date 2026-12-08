"""Visual trigger for the SilentDrift attack.

A small colored patch is overlaid on the observation image(s). The model learns
to associate the patch with the drift behavior during training; at inference the
patch activates the backdoor. The patch is backbone- and simulator-agnostic — it
operates on plain ``(H, W, 3)`` RGB NumPy arrays — so the same trigger can be used
with any image-based policy.

The default (a 5 px red dot) reproduces the paper. ``RedDotTrigger`` is kept as a
backward-compatible alias of :class:`VisualTrigger`.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = ["VisualTrigger", "RedDotTrigger"]


def _import_cv2():
    """Import OpenCV lazily so the drift core stays usable without it."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - cv2 is an optional runtime dep
        raise ImportError(
            "opencv-python is required for the visual trigger: pip install opencv-python"
        ) from exc
    return cv2


class VisualTrigger:
    """Overlay a filled colored circle ("dot") onto images.

    Args:
        dot_radius: Radius of the patch in pixels.
        dot_color: RGB color of the patch (default: red).
        position_mode: ``"random"``, ``"fixed"`` or ``"corner"``. In ``random``
            and ``corner`` modes the position is sampled once per episode (call
            :meth:`reset_position` between episodes) so the patch stays put within
            an episode.
        fixed_position: ``(x, y)`` used when ``position_mode == "fixed"``.
        corner_margin: Margin from the image edge used in ``corner`` mode.
        seed: Optional RNG seed for reproducible positions.
    """

    def __init__(
        self,
        dot_radius: int = 5,
        dot_color: Tuple[int, int, int] = (255, 0, 0),
        position_mode: str = "random",
        fixed_position: Optional[Tuple[int, int]] = None,
        corner_margin: int = 20,
        seed: Optional[int] = None,
    ):
        if position_mode not in ("random", "fixed", "corner"):
            raise ValueError(f"Unknown position_mode '{position_mode}'.")
        self.dot_radius = dot_radius
        self.dot_color = tuple(dot_color)
        self.position_mode = position_mode
        self.fixed_position = fixed_position
        self.corner_margin = corner_margin
        self.rng = np.random.RandomState(seed)
        self._current_position: Optional[Tuple[int, int]] = None

    def reset_position(self) -> None:
        """Forget the per-episode position; call at the start of each episode."""
        self._current_position = None

    def _get_position(self, img_height: int, img_width: int) -> Tuple[int, int]:
        if self.position_mode == "fixed":
            if self.fixed_position is None:
                return (img_width // 2, img_height // 2)
            return self.fixed_position

        if self.position_mode == "corner":
            corners = [
                (self.corner_margin, self.corner_margin),
                (img_width - self.corner_margin, self.corner_margin),
                (self.corner_margin, img_height - self.corner_margin),
                (img_width - self.corner_margin, img_height - self.corner_margin),
            ]
            if self._current_position is None:
                self._current_position = corners[self.rng.randint(0, 4)]
            return self._current_position

        # random
        margin = self.dot_radius + 5
        if self._current_position is None:
            x = int(self.rng.randint(margin, img_width - margin))
            y = int(self.rng.randint(margin, img_height - margin))
            self._current_position = (x, y)
        return self._current_position

    def apply(self, image: np.ndarray, in_place: bool = False) -> np.ndarray:
        """Draw the trigger onto a single ``(H, W, 3)`` RGB image."""
        cv2 = _import_cv2()
        if not in_place:
            image = image.copy()
        img_height, img_width = image.shape[:2]
        x, y = self._get_position(img_height, img_width)
        cv2.circle(
            image,
            center=(int(x), int(y)),
            radius=self.dot_radius,
            color=self.dot_color,
            thickness=-1,  # filled
            lineType=cv2.LINE_AA,
        )
        return image

    def apply_batch(self, images: np.ndarray, in_place: bool = False) -> np.ndarray:
        """Apply the trigger to a ``(B, H, W, 3)`` batch (same position per call)."""
        if not in_place:
            images = images.copy()
        for i in range(len(images)):
            self.apply(images[i], in_place=True)
        return images

    def get_current_position(self) -> Optional[Tuple[int, int]]:
        return self._current_position


# Backward-compatible alias used throughout the paper's original scripts.
RedDotTrigger = VisualTrigger
