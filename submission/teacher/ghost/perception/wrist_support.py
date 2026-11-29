# Vendored from rc/perception/wrist_support.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""Conservative support-height hypotheses for a single associated wrist detection."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SupportFit:
    decision: str
    position: np.ndarray | None = None
    candidates: tuple[dict, ...] = ()


def _height(camera, uv, z):
    origin, direction = camera.unproject_ray(*uv)
    if direction[2] >= -1e-5 or z >= origin[2]:
        return None
    point = origin + (z - origin[2]) / direction[2] * direction
    return point if np.all(np.isfinite(point)) else None


def _support_surfaces(state, shape, pose):
    yield "table", state.table_z, None
    yield "block", state.fixture.block_top_z, None
    for name, seat in state.seats.items():
        if seat.kind == "tray" or (seat.kind == "hex_pocket" and shape == "nut" and pose == "flat"):
            prefix = "tray" if seat.kind == "tray" else "pocket"
            yield f"{prefix}:{name}", seat.floor_z, seat


def _surface_contains(label, seat, vertices, anchor, camera, state):
    fixture = state.fixture
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    local = np.array([[c, -s], [s, c]])
    origin = np.array([fixture.x, fixture.y])
    half = np.array(fixture.half_footprint)
    v = (vertices[:, :2] - origin) @ local
    lo, hi = v.min(axis=0), v.max(axis=0)
    margin = 0.005
    if label == "table":
        # Reject points under the fixture and rays passing through its top, even when the table intersection is clear.
        if np.all(lo <= half + margin) and np.all(hi >= -half - margin):
            return False
        block_hit = _height(camera, anchor, fixture.block_top_z)
        return block_hit is None or np.any(np.abs((block_hit[:2] - origin) @ local) > half + margin)
    if seat is not None:
        if seat.kind == "tray":
            seat_v = (vertices[:, :2] - seat.xy) @ local
            return bool(np.all(np.abs(seat_v) <= np.asarray(seat.half) - 0.002))
        angles = seat.flat_normal_yaw + np.arange(6) * (math.pi / 3)
        normals = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        return bool(np.all((vertices[:, :2] - seat.xy) @ normals.T <= 0.5 * seat.across_flats - 0.001))

    if (lo[0] < fixture.block_x[0] + margin or hi[0] > fixture.block_x[1] - margin
            or lo[1] < -half[1] + margin or hi[1] > half[1] - margin):
        return False
    # A fully spanning part can rest across an opening. A part entirely inside it cannot use the block surface.
    for opening in state.seats.values():
        if opening.kind not in ("hole_vertical", "hex_pocket"):
            continue
        radius = max(opening.diameter * 0.5, opening.across_flats / math.sqrt(3)) + opening.chamfer
        if radius and np.max(np.linalg.norm(vertices[:, :2] - opening.xy, axis=1)) <= radius:
            return False
    return True


def _near_part(center, radius, state, cur):
    for name, part in state.parts.items():
        if name == cur.name:
            continue
        kit = part.kit
        if kit.shape == "bolt":
            width = (kit.length + kit.head_height) if part.cls() == "lying" else kit.across_flats
        elif kit.shape == "nut":
            width = 2 * kit.across_flats / math.sqrt(3)
        else:
            width = kit.outer_diameter
        if np.linalg.norm(center[:2] - part.pos[:2]) < radius + 0.5 * width + 0.006:
            return True
    return False


def _evidence(vision, part, position, rotation, camera, box, size, keypoints,
              keypoint_xy, keypoint_indices, crop, edge_distance):
    import cv2

    raster = vision._rasterize_part_in_crop(part, position, rotation, camera, box, pad=0)
    if raster is None:
        return None
    (mx, my, _, _), solid, hole = raster
    outer = np.ascontiguousarray(solid | hole, dtype=np.uint8)
    ys, xs = np.where(outer)
    if not xs.size:
        return None
    apparent = np.array([np.ptp(xs) + 1, np.ptp(ys) + 1])
    size_error = float(np.mean(np.abs(apparent - size) / size))
    ey, ex = np.where(outer & ~cv2.erode(outer, np.ones((3, 3), dtype=np.uint8),
                                       borderType=cv2.BORDER_CONSTANT, borderValue=0))
    ex, ey = ex + mx - crop[0], ey + my - crop[1]
    h, w = edge_distance.shape
    visible = (ex >= 0) & (ey >= 0) & (ex < w) & (ey < h)
    if len(ex) < 20 or visible.mean() < 0.9:
        return None
    outline = float(np.mean(edge_distance[ey[visible], ex[visible]] <= 2.0))

    if part.shape == "bolt":
        u, v, depth = camera.project(position + keypoints[keypoint_indices])
        if np.min(depth) <= 0.08:
            return None
        keypoint_error = float(np.mean(np.linalg.norm(np.column_stack((u, v)) - keypoint_xy, axis=1)) / max(size))
    else:
        # A flat ring cannot resolve its printed body-axis yaw from one picture. Rim keypoints constrain radius.
        radius = 0.5 * (part.outer_diameter if part.shape == "washer" else part.across_flats)
        hits = [_height(camera, uv, position[2]) for uv in keypoint_xy[1:]]
        if any(hit is None for hit in hits):
            return None
        keypoint_error = float(np.mean([abs(np.linalg.norm(hit[:2] - position[:2]) / radius - 1) for hit in hits]))
    score = outline - 0.8 * size_error - 0.3 * keypoint_error
    return {"outline": outline, "size_error": size_error, "keypoint_error": keypoint_error, "score": score}


def fit_support(img, detection, camera, state, cur, pose, rotation, vision, *, held=None):
    """Evaluate incumbent and physically feasible supports using genuine image contour, size and keypoint evidence."""
    import cv2

    if held is not None or (cur.shape, pose) not in {
            ("washer", "flat"), ("nut", "flat"), ("bolt", "lying"), ("bolt", "standing")}:
        return SupportFit("insufficient_evidence")
    part = vision.KIT_PARTS.get(cur.kit_id)
    if part is None or detection.class_name != cur.kit_id or detection.conf < 0.80:
        return SupportFit("insufficient_evidence")
    h, w = img.shape[:2]
    xyxy = np.asarray(detection.xyxy)
    size = xyxy[2:] - xyxy[:2]
    if (not np.all(np.isfinite(xyxy)) or min(size) < 14 or max(size) > 150 or
            min(xyxy[:2]) < 5 or np.any(xyxy[2:] >= np.array([w, h]) - 5)):
        return SupportFit("insufficient_evidence")

    if cur.shape == "bolt":
        indices = [k for k in (1, 2) if detection.usable_kpt(k, w, h, 0.55)]
        if len(indices) != 2 or np.linalg.norm(detection.kpts_xy[1] - detection.kpts_xy[2]) < 5:
            return SupportFit("insufficient_evidence")
        yaw = math.atan2(rotation[1, 0], rotation[0, 0]) if pose == "lying" else 0.0
        _, rotation, _ = vision._part_pose_world(part, pose, 0.0, 0.0, yaw)
        local = np.array([[0.0, 0.0, 0.0], [cur.kit.head_x, 0.0, 0.0], [cur.kit.tip_x, 0.0, 0.0]])
    else:
        indices = [k for k in (0, 1, 2) if detection.usable_kpt(k, w, h, 0.55)]
        if len(indices) < 2 or indices[0] != 0 or abs(float(rotation[2, 2])) < 0.95:
            return SupportFit("insufficient_evidence")
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        _, rotation, _ = vision._part_pose_world(part, "lying", 0.0, 0.0, yaw)
        local = np.zeros((3, 3))
    keypoints = local @ rotation.T
    keypoint_xy = detection.kpts_xy[indices]
    if not np.all(np.isfinite(keypoint_xy)):
        return SupportFit("insufficient_evidence")

    solid = np.concatenate(vision._PART_PRIMS_CACHE[part.part_id]["solids"]) @ rotation.T
    bottom = float(solid[:, 2].min())
    radius = float(np.linalg.norm(solid[:, :2], axis=1).max())
    box = tuple(int(v) for v in (*np.floor(xyxy[:2]), *np.ceil(xyxy[2:])))
    x0, y0 = max(0, box[0] - 12), max(0, box[1] - 12)
    x1, y1 = min(w, box[2] + 12), min(h, box[3] + 12)
    patch = np.ascontiguousarray(img[y0:y1, x0:x1])
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 20, 50)
    if np.count_nonzero(edges) < 20:
        return SupportFit("insufficient_evidence")
    edge_distance = cv2.distanceTransform(np.asarray(edges == 0, dtype=np.uint8), cv2.DIST_L2, 3)

    fits = []
    surfaces = [("current", float(cur.pos[2]) + bottom, None), *_support_surfaces(state, cur.shape, pose)]
    for label, floor, seat in surfaces:
        z = floor - bottom
        anchors = indices if cur.shape == "bolt" else [0]
        positions = []
        for k in anchors:
            point = _height(camera, detection.kpts_xy[k], z + keypoints[k, 2])
            if point is None:
                break
            positions.append(point - keypoints[k])
        if len(positions) != len(anchors):
            continue
        position = np.mean(positions, axis=0)
        if label != "current" and (np.linalg.norm(position[:2] - cur.pos[:2]) > 0.045 or
                _near_part(position, radius, state, cur) or
                not _surface_contains(label, seat, solid + position, keypoint_xy[0], camera, state)):
            continue
        receipt = _evidence(vision, part, position, rotation, camera, box, size, keypoints,
                            keypoint_xy, indices, (x0, y0), edge_distance)
        if receipt is not None:
            fits.append(({"support": label, "z": float(z), **receipt}, position))
    receipts = tuple(row for row, _ in fits)
    if not fits or fits[0][0]["support"] != "current":
        return SupportFit("insufficient_evidence", candidates=receipts)
    if len(fits) == 1:
        return SupportFit("no_support", candidates=receipts)
    best, position = max(fits[1:], key=lambda fit: fit[0]["score"])
    if abs(position[2] - cur.pos[2]) < 0.006:
        return SupportFit("keep_current", candidates=receipts)
    if best["outline"] < 0.65 or best["size_error"] > 0.18 or best["keypoint_error"] > 0.36:
        return SupportFit("insufficient_evidence", candidates=receipts)
    current = fits[0][0]
    if best["outline"] - current["outline"] < 0.10 or best["size_error"] > current["size_error"] + 0.025:
        return SupportFit("ambiguous", candidates=receipts)
    for competitor, _ in fits:
        if abs(competitor["z"] - best["z"]) >= 0.006 and best["score"] - competitor["score"] < 0.12:
            return SupportFit("ambiguous", candidates=receipts)
    return SupportFit("applied", position, receipts)
