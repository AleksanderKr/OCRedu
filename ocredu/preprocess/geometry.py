"""Steps that correct the geometry of a page: rotation and perspective."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ocredu.preprocess.base import STEPS, Step, ink_mask, to_gray
from ocredu.types import StepOutput


@STEPS.add
@dataclass
class Deskew(Step):
    """Rotate the image so that text lines become horizontal."""

    name = "deskew"
    max_angle: float = 15.0

    def run(self, image: np.ndarray) -> StepOutput:
        """Find the angle, rotate the image and report the angle in degrees."""
        angle = find_skew(image, self.max_angle)
        if abs(angle) < 0.1:
            return StepOutput(image, {"angle_deg": 0.0})
        return StepOutput(rotate(image, angle), {"angle_deg": round(angle, 2)})


@STEPS.add
@dataclass
class Perspective(Step):
    """Find a page photographed at an angle and flatten it to a rectangle."""

    name = "perspective"
    min_area: float = 0.2
    min_solidity: float = 0.95

    def run(self, image: np.ndarray) -> StepOutput:
        """Flatten the page, or return the image unchanged when no page is found."""
        corners = find_page(image, self.min_area, self.min_solidity)
        if corners is None:
            return StepOutput(image, {"found_page": False})
        info = {"found_page": True, "corners": corners.round().astype(int).tolist()}
        return StepOutput(flatten_page(image, corners), info)


def shrink(image: np.ndarray, max_side: int = 1000) -> np.ndarray:
    """Reduce a large image so that its longer side has at most max_side pixels."""
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def line_contrast(mask: np.ndarray, angle: float) -> float:
    """Rotate the mask and measure how strongly ink is concentrated in separate rows."""
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return float(np.var(rotated.sum(axis=1, dtype=np.float64)))


def find_skew(image: np.ndarray, max_angle: float) -> float:
    """Find the rotation that makes text lines horizontal, first coarsely, then precisely."""
    mask = ink_mask(shrink(to_gray(image)))
    if not mask.any():
        return 0.0
    coarse = np.arange(-max_angle, max_angle + 1e-9, 0.5)
    best = max(coarse, key=lambda angle: line_contrast(mask, angle))
    fine = np.arange(max(best - 0.5, -max_angle), min(best + 0.5, max_angle) + 1e-9, 0.05)
    return float(max(fine, key=lambda angle: line_contrast(mask, angle)))


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the image, enlarge the canvas to fit it and fill the corners with white."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = round(h * sin + w * cos), round(h * cos + w * sin)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def page_masks(image: np.ndarray) -> list[np.ndarray]:
    """Return masks of areas with little colour and of bright areas, both split with Otsu's method."""
    masks = []
    if image.ndim == 3:
        colour = cv2.GaussianBlur(image.max(axis=2) - image.min(axis=2), (5, 5), 0)
        masks.append(cv2.threshold(colour, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1])
    gray = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
    masks.append(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    return masks


def largest_shape(mask: np.ndarray) -> np.ndarray | None:
    """Fill holes, remove thin parts and return the outline of the largest area, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = cv2.drawContours(np.zeros_like(mask), contours, -1, 255, cv2.FILLED)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea, default=None)


def find_page(image: np.ndarray, min_area: float, min_solidity: float) -> np.ndarray | None:
    """Return the four corners of the page, or None when no mask has a clear quadrilateral."""
    small = shrink(image)
    size = small.shape[0] * small.shape[1]
    for mask in page_masks(small):
        contour = largest_shape(mask)
        if contour is None:
            continue
        hull = cv2.convexHull(contour)
        area = cv2.contourArea(hull)
        if not min_area * size <= area <= 0.98 * size:
            continue
        if cv2.contourArea(contour) < min_solidity * area:
            continue
        polygon = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(polygon) == 4:
            return order_corners(polygon) * (image.shape[1] / small.shape[1])
    return None


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order corners as top left, top right, bottom right, bottom left."""
    points = points.reshape(4, 2).astype(np.float32)
    total = points.sum(axis=1)
    difference = points[:, 1] - points[:, 0]
    return points[[total.argmin(), difference.argmin(), total.argmax(), difference.argmax()]]


def flatten_page(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Map the area between the corners to a rectangle."""
    tl, tr, br, bl = corners
    width = round(float(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = round(float(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)