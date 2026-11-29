"""OpenCV detection of hand-drawn A4 marks and printed-column cap surfaces."""

import itertools

import cv2
import numpy as np

WIDTH, HEIGHT = 0.210, 0.297
PLANE = np.array(
    [
        [0, 0],
        [WIDTH, 0],
        [WIDTH, HEIGHT],
        [0, HEIGHT],
        [WIDTH / 2, 0],
        [WIDTH, HEIGHT / 2],
        [WIDTH / 2, HEIGHT],
        [0, HEIGHT / 2],
        [WIDTH / 2, HEIGHT / 2],
    ],
    float,
)
HEIGHTS = (0.085725, 0.0635)


def ink_mask(image, color="blue"):
    image = np.asarray(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    if color == "blue":
        neutral = (hsv[..., 1] < 110) & (hsv[..., 2] > np.percentile(hsv[..., 2], 70))
        if neutral.sum() > 100:
            white = np.median(image[neutral], axis=0).clip(20)
            gain = (white.max() / white).clip(0.7, 1.7)
            corrected = np.uint8(np.clip(image * gain, 0, 255))
            hsv = cv2.cvtColor(corrected, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        background = cv2.GaussianBlur(gray, (0, 0), 3).astype(float)
        contrast = background - gray.astype(float)
        original = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        cool_ink = (
            (original[..., 0] >= 45)
            & (original[..., 0] <= 145)
            & (original[..., 1] >= 50)
            & (contrast > 9)
        )
        strong_blue = cv2.inRange(hsv, (85, 70, 25), (140, 255, 255)) > 0
        return np.uint8(cool_ink | strong_blue) * 255
    return cv2.inRange(hsv, (0, 0, 0), (180, 255, 100))


def _line(points, seed, threshold=1.3):
    if len(points) < 3:
        return None
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, len(points), (240, 2))
    a, b = points[pairs[:, 0]], points[pairs[:, 1]]
    vectors = b - a
    lengths = np.linalg.norm(vectors, axis=1)
    direction = vectors / np.maximum(lengths[:, None], 1e-9)
    distance = np.abs(
        (points[None, :, 0] - a[:, None, 0]) * direction[:, None, 1]
        - (points[None, :, 1] - a[:, None, 1]) * direction[:, None, 0]
    )
    support = distance < threshold
    score = support.sum(1) * (lengths > 2)
    best = int(score.argmax())
    if score[best] < 3:
        return None
    vx, vy, x, y = cv2.fitLine(
        points[support[best]].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01
    ).ravel()
    return np.array([x, y]), np.array([vx, vy]), support[best]


def junctions(image, color="blue"):
    mask = ink_mask(image, color)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if (
            not 3 <= area <= image.shape[0] * image.shape[1] * 0.015
            or min(width, height) < 2
            or max(width, height) > image.shape[1] * 0.15
        ):
            continue
        yy, xx = np.nonzero(labels[y : y + height, x : x + width] == index)
        points = np.c_[xx, yy].astype(float)
        if min(width, height) <= 4 or area < 12:
            result.append(
                dict(
                    pixel=(points.mean(0) + [x, y]).tolist(),
                    arms=0,
                    area=int(area),
                    color=color,
                    bbox=[int(x), int(y), int(width), int(height)],
                )
            )
            continue
        tolerance = max(0.7, min(1.5, min(width, height) / 6))
        first = _line(points, index, tolerance)
        if first is None:
            continue
        second = _line(points[~first[2]], index + 1000, tolerance)
        if (
            second is None
            or abs((first[1][0] * second[1][1] - first[1][1] * second[1][0])) < 0.3
        ):
            continue
        matrix = np.column_stack([first[1], -second[1]])
        crossing = (
            first[0] + np.linalg.solve(matrix, second[0] - first[0])[0] * first[1]
        )
        if not (-2 <= crossing[0] <= width + 2 and -2 <= crossing[1] <= height + 2):
            continue
        arms = 0
        for line in (first, second):
            coordinates = (points - crossing) @ line[1]
            near = (
                np.abs(
                    (
                        (points - crossing)[:, 0] * line[1][1]
                        - (points - crossing)[:, 1] * line[1][0]
                    )
                )
                < 2
            )
            coordinates = coordinates[near]
            if len(coordinates):
                arms += int(np.percentile(coordinates, 95) > 1.5)
                arms += int(np.percentile(coordinates, 5) < -1.5)
        result.append(
            dict(
                pixel=(crossing + [x, y]).tolist(),
                arms=arms,
                area=int(area),
                color=color,
                bbox=[int(x), int(y), int(width), int(height)],
            )
        )
    return result


def _quadrilaterals(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 100), (180, 105, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours = []
    for saturation in (40, 75, 105):
        candidate = cv2.inRange(hsv, (0, 0, 100), (180, saturation, 255))
        candidate = cv2.morphologyEx(
            candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        contours.extend(
            cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        )
    result = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
        hull = cv2.convexHull(contour)
        fraction = cv2.contourArea(hull) / (image.shape[0] * image.shape[1])
        if not 0.015 < fraction < 0.8:
            continue
        for epsilon in (0.015, 0.025, 0.045):
            polygon = cv2.approxPolyDP(hull, epsilon * cv2.arcLength(hull, True), True)
            if len(polygon) == 4:
                quad = polygon[:, 0].astype(float)
                result.append(quad)
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 110)
                yy, xx = np.nonzero(edges)
                edge_points = np.c_[xx, yy].astype(float)
                lines = []
                for edge in range(4):
                    a, b = quad[edge], quad[(edge + 1) % 4]
                    direction = (b - a) / np.linalg.norm(b - a)
                    relative = edge_points - a
                    near = (
                        (
                            np.abs(
                                (
                                    relative[:, 0] * direction[1]
                                    - relative[:, 1] * direction[0]
                                )
                            )
                            < 20
                        )
                        & ((relative @ direction) > -10)
                        & ((relative @ direction) < np.linalg.norm(b - a) + 10)
                    )
                    line = _line(edge_points[near], 900 + edge, 1.5)
                    if line is None or abs(line[1] @ direction) < 0.8:
                        break
                    lines.append(line)
                if len(lines) == 4:
                    fitted = []
                    for edge in range(4):
                        a, b = lines[(edge - 1) % 4], lines[edge]
                        matrix = np.column_stack([a[1], -b[1]])
                        if abs(np.linalg.det(matrix)) < 0.1:
                            break
                        fitted.append(
                            a[0] + np.linalg.solve(matrix, b[0] - a[0])[0] * a[1]
                        )
                    if len(fitted) == 4:
                        result.append(np.array(fitted))
                break
    return result


def paper_hypotheses(image, inset=None):
    features = junctions(image)
    if len(features) < 4:
        raise ValueError(
            f"Paper: found {len(features)} blue junctions; need at least four visible L/T/+ marks"
        )
    pixels = np.array([f["pixel"] for f in features])
    kinds = np.array([f["arms"] for f in features])
    expected_kinds = np.array([2] * 4 + [3] * 4 + [4])
    result = []
    quads = _quadrilaterals(image)
    white_quads = len(quads)
    ts = [f for f in features if f["arms"] == 3 and f["area"] >= 15]
    ts = [
        f
        for f in ts
        if np.median(
            image[
                max(0, int(f["pixel"][1]) - 10) : int(f["pixel"][1]) + 11,
                max(0, int(f["pixel"][0]) - 10) : int(f["pixel"][0]) + 11,
            ]
        )
        > 120
    ]
    for group in itertools.combinations(ts[:16], 4):
        diamond = np.array([f["pixel"] for f in group])
        diamond = diamond[
            np.argsort(np.arctan2(*(diamond - diamond.mean(0))[:, ::-1].T))
        ]
        if (
            not cv2.isContourConvex(diamond.astype(np.float32))
            or cv2.contourArea(diamond.astype(np.float32))
            < image.shape[0] * image.shape[1] * 0.015
        ):
            continue
        h = cv2.getPerspectiveTransform(
            PLANE[4:8].astype(np.float32), diamond.astype(np.float32)
        )
        corners = cv2.perspectiveTransform(PLANE[None, :4].astype(np.float32), h)[0]
        quads.append(corners)
    for quad_index, quad in enumerate(quads):
        for reverse in (False, True):
            for shift in range(4):
                corners = np.roll(quad[::-1] if reverse else quad, shift, axis=0)
                h = cv2.getPerspectiveTransform(
                    PLANE[:4].astype(np.float32), corners.astype(np.float32)
                )
                predicted = cv2.perspectiveTransform(PLANE[None].astype(np.float32), h)[
                    0
                ]
                distances = np.linalg.norm(predicted[:, None] - pixels[None], axis=2)
                # Shape disambiguates elevated crosses from paper L/T marks.
                cost = (
                    distances
                    + ((expected_kinds[:, None] != kinds[None]) & (kinds[None] != 0))
                    * 3
                )
                selected = cost.argmin(1)
                radius = max(
                    8, np.sqrt(abs(cv2.contourArea(corners.astype(np.float32)))) * 0.045
                )
                valid = distances[np.arange(9), selected] < radius
                valid &= cost[np.arange(9), selected] < radius + 2
                indices = np.flatnonzero(valid)
                if len(indices) < 4 or len(set(selected[indices])) != len(indices):
                    continue
                metric = PLANE.copy()
                if inset is None and quad_index < white_quads:
                    coordinates = cv2.perspectiveTransform(
                        pixels[selected[indices]][None].astype(np.float32),
                        np.linalg.inv(h),
                    )[0]
                    offsets = []
                    for axis, extent in ((0, WIDTH), (1, HEIGHT)):
                        values = []
                        for point_index, coordinate in zip(indices, coordinates):
                            if PLANE[point_index, axis] == 0:
                                values.append(coordinate[axis])
                            if PLANE[point_index, axis] == extent:
                                values.append(extent - coordinate[axis])
                        offsets.append(
                            float(np.clip(np.median(values), 0, 0.015))
                            if values
                            else 0.0
                        )
                else:
                    offsets = [0.0, 0.0] if inset is None else inset
                metric[:, 0] = (
                    offsets[0] + PLANE[:, 0] * (WIDTH - 2 * offsets[0]) / WIDTH
                )
                metric[:, 1] = (
                    offsets[1] + PLANE[:, 1] * (HEIGHT - 2 * offsets[1]) / HEIGHT
                )
                fitted, inliers = cv2.findHomography(
                    metric[indices], pixels[selected[indices]], cv2.RANSAC, 5
                )
                if fitted is None or inliers.sum() < 4:
                    continue
                indices = indices[inliers.ravel().astype(bool)]
                observed = pixels[selected[indices]]
                grid = cv2.perspectiveTransform(PLANE[None].astype(np.float32), fitted)[
                    0
                ]
                marker_grid = cv2.perspectiveTransform(
                    metric[None].astype(np.float32), fitted
                )[0]
                error = float(
                    np.sqrt(
                        np.mean(np.sum((marker_grid[indices] - observed) ** 2, axis=1))
                    )
                )
                result.append(
                    dict(
                        H=fitted,
                        outline=corners if quad_index < white_quads else None,
                        object_xy=metric,
                        inset=offsets,
                        indices=indices,
                        pixels=observed,
                        grid=grid,
                        features=features,
                        score=error + 2 * (9 - len(indices)),
                    )
                )
    if not result:
        raise ValueError(
            "Paper: white outline and blue L/T/+ layout do not agree; uncover more of the sheet"
        )
    return sorted(result, key=lambda r: r["score"])[:16]


def cap_candidates(image):
    """Detect small neutral cap surfaces and count ink components inside them."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    blue = ink_mask(image)
    found = []
    cap_contours = []
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 100)
    for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if not 40 < area < image.shape[0] * image.shape[1] * 0.015:
            continue
        q = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        m = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(m, q, 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        values = hsv[m > 0]
        if (
            len(values)
            and np.median(values[:, 1]) < 100
            and np.median(values[:, 2]) > 140
        ):
            cap_contours.append(contour)
    for saturation, value in itertools.product((45, 75, 110), (130, 180, 210, 235)):
        mask = cv2.inRange(hsv, (0, 0, value), (180, saturation, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in [*contours, *cap_contours]:
            area = cv2.contourArea(contour)
            if not 30 < area < image.shape[0] * image.shape[1] * 0.015:
                continue
            hull = cv2.convexHull(contour)
            if area / max(cv2.contourArea(hull), 1) < 0.65:
                continue
            polygon = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
            x, y, w, h = cv2.boundingRect(hull)
            if not 0.25 < w / max(h, 1) < 4:
                continue
            m = cv2.moments(hull)
            center = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
            if len(polygon) == 4:
                q = polygon[:, 0].astype(float)
                a, b = q[0], q[2]
                c, d = q[1], q[3]
                matrix = np.column_stack([b - a, -(d - c)])
                if abs(np.linalg.det(matrix)) > 1:
                    center = a + np.linalg.solve(matrix, c - a)[0] * (b - a)
            capmask = np.zeros(mask.shape, np.uint8)
            cv2.fillConvexPoly(capmask, hull, 255)
            capmask = cv2.erode(capmask, np.ones((3, 3), np.uint8))
            ink = cv2.bitwise_and(blue, capmask)
            n, _, stats, _ = cv2.connectedComponentsWithStats(ink)
            marks = sum(
                1
                for i in range(1, n)
                if 3 <= stats[i, 4] <= area * 0.3 and min(stats[i, 2:4]) >= 2
            )
            border = (
                x <= 0 or y <= 0 or x + w >= image.shape[1] or y + h >= image.shape[0]
            )
            candidate = dict(
                pixel=center,
                area=float(area),
                crosses=marks,
                clipped=border,
                polygon=hull[:, 0].tolist(),
            )
            duplicate = next(
                (
                    v
                    for v in found
                    if np.linalg.norm(v["pixel"] - center) < min(w, h) * 0.4
                ),
                None,
            )
            if duplicate is None:
                found.append(candidate)
            elif marks in (1, 3) and duplicate["crosses"] not in (1, 3):
                duplicate.update(candidate)
    return found
