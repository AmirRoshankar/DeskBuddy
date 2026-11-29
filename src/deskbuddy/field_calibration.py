"""RGB-only A4 L/T/+ and elevated-column calibration, with no motor imports.

The fixed paper defines metric scale. Column heights constrain elevated
geometry; column XY positions are estimated rather than assumed at corners.
An existing paper-to-base registration is preserved, never inferred from an
unmarked robot base. Unsuccessful candidates never mutate the saved config.
"""

import itertools
import time
from copy import deepcopy

import cv2
import numpy as np
from scipy.optimize import least_squares

from .field_detection import (
    HEIGHT,
    HEIGHTS,
    PLANE,
    WIDTH,
    cap_candidates,
    paper_hypotheses,
)
from .live_alignment import camera_matrix


def _pose(points, pixels, k, size, optimize_focal=False):
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    planar = np.ptp(points[:, 2]) < 1e-8
    ok, r, t = cv2.solvePnP(
        points,
        pixels,
        k,
        None,
        flags=cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_SQPNP,
    )
    if not ok:
        raise ValueError("RGB pose initialization failed")
    start = np.r_[r.ravel(), t.ravel(), np.log(k[0, 0])]

    def matrix(x):
        fit = k.copy()
        if optimize_focal:
            fit[0, 0] = np.exp(x[6])
            fit[1, 1] = np.exp(x[6]) * k[1, 1] / k[0, 0]
        return fit

    def residual(x):
        return (
            cv2.projectPoints(points, x[:3], x[3:6], matrix(x), None)[0].reshape(-1, 2)
            - pixels
        ).ravel()

    lower = np.r_[np.full(6, -np.inf), np.log(size[0] * 0.3)]
    upper = np.r_[np.full(6, np.inf), np.log(size[0] * 4)]
    if not optimize_focal:
        lower[-1], upper[-1] = start[-1] - 1e-8, start[-1] + 1e-8
    fit = least_squares(
        residual, start, bounds=(lower, upper), loss="soft_l1", f_scale=2, max_nfev=120
    )
    camera = np.eye(4)
    camera[:3, :3] = cv2.Rodrigues(fit.x[:3])[0]
    camera[:3, 3] = fit.x[3:6]
    inverse = np.linalg.inv(camera)
    if (
        inverse[2, 3] <= 0.08
        or (points @ camera[:3, :3].T + camera[:3, 3])[:, 2].min() <= 0
    ):
        raise ValueError(
            "Camera pose is below the paper or points are behind the camera"
        )
    errors = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
    return inverse, matrix(fit.x), errors


def _project(points, camera_pose, k):
    inverse = np.linalg.inv(camera_pose)
    return cv2.projectPoints(
        np.asarray(points, float),
        cv2.Rodrigues(inverse[:3, :3])[0],
        inverse[:3, 3],
        k,
        None,
    )[0].reshape(-1, 2)


def _at_height(pixel, pose, k, height):
    ray = pose[:3, :3] @ (np.linalg.inv(k) @ np.r_[pixel, 1.0])
    scale = (height - pose[2, 3]) / ray[2]
    if scale <= 0:
        raise ValueError("Column top is not in front of camera")
    return pose[:3, 3] + scale * ray


def columns(image, hypothesis, pose, k, tall_corner=None):
    surfaces = cap_candidates(image)
    result = []
    for corner in range(4) if tall_corner is None else [tall_corner]:
        choices = []
        for height, index, count in (
            (HEIGHTS[0], corner, 3),
            (HEIGHTS[1], (corner + 2) % 4, 1),
        ):
            outward = PLANE[index] - PLANE[:4].mean(0)
            outward /= np.linalg.norm(outward)
            expected = _project(
                [np.r_[PLANE[index] + outward * 0.015, height]], pose, k
            )[0]
            radius = max(18, image.shape[1] * 0.08)
            options = []
            for surface in surfaces:
                distance = np.linalg.norm(surface["pixel"] - expected)
                if distance > radius:
                    continue
                location = _at_height(surface["pixel"], pose, k, height)
                displacement = location[:2] - PLANE[index]
                if (
                    np.linalg.norm(displacement) > 0.080
                    or displacement @ outward < -0.015
                ):
                    continue
                # Caps may be too small to resolve all crosses in one view.
                # Cross count ranks identities; the paired view supplies a
                # second observation, never a hard-coded image coordinate.
                penalty = abs(surface["crosses"] - count) * 3 + (
                    8 if surface["clipped"] else 0
                )
                options.append(
                    (
                        distance + penalty - 3 * np.log(max(surface["area"], 1)),
                        surface,
                        location,
                    )
                )
            if not options:
                break
            choices.append(
                [
                    dict(
                        height_m=height,
                        corner=index,
                        pixel=surface["pixel"],
                        point=location,
                        crosses=count,
                        detected_crosses=surface["crosses"],
                        clipped=surface["clipped"],
                    )
                    for _, surface, location in sorted(options, key=lambda row: row[0])[
                        :3
                    ]
                ]
            )
        if len(choices) == 2:
            result.extend([list(pair) for pair in itertools.product(*choices)])
    return result


def refine_cap_pixels(primary, secondary, pose1, pose2, k1, k2, caps, other):
    """Use plane-rectified RGB templates to refine low-resolution cap centres."""
    first = cv2.cvtColor(primary, cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(secondary, cv2.COLOR_RGB2GRAY)
    for cap, peer in zip(caps, other):
        points = np.c_[PLANE[:4], np.full(4, cap["height_m"])]
        pp = _project(points, pose1, k1).astype(np.float32)
        sp = _project(points, pose2, k2).astype(np.float32)
        h = cv2.getPerspectiveTransform(sp, pp)
        warped = cv2.warpPerspective(second, h, (primary.shape[1], primary.shape[0]))
        mapped = cv2.perspectiveTransform(np.float32([[peer["pixel"]]]), h)[0, 0]
        half = 10
        x, y = np.rint(mapped).astype(int)
        if (
            min(x - half, y - half) < 0
            or x + half >= warped.shape[1]
            or y + half >= warped.shape[0]
        ):
            continue
        template = warped[y - half : y + half + 1, x - half : x + half + 1]
        cx, cy = np.rint(cap["pixel"]).astype(int)
        left, top = max(0, cx - 28), max(0, cy - 28)
        right, bottom = min(first.shape[1], cx + 29), min(first.shape[0], cy + 29)
        region = first[top:bottom, left:right]
        matches = []
        for scale in (0.85, 1.0, 1.15):
            patch = cv2.resize(template, None, fx=scale, fy=scale)
            if (
                min(patch.shape) < 7
                or patch.shape[0] > region.shape[0]
                or patch.shape[1] > region.shape[1]
                or patch.std() < 5
            ):
                continue
            scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, position = cv2.minMaxLoc(scores)
            pixel = np.array(
                [
                    left + position[0] + (patch.shape[1] - 1) / 2,
                    top + position[1] + (patch.shape[0] - 1) / 2,
                ]
            )
            matches.append((score, pixel))
        if matches:
            score, pixel = max(matches, key=lambda r: r[0])
            if score > 0.55:
                cap["pixel"] = pixel
                cap["template_score"] = float(score)


def _joint_fit(
    a, b, pose1, pose2, k1, k2, caps, other, size, omit=None, freeze_intrinsics=False
):
    """Fit both poses, webcam intrinsics, and independent column XY offsets."""

    def parameters(pose):
        inverse = np.linalg.inv(pose)
        return np.r_[cv2.Rodrigues(inverse[:3, :3])[0].ravel(), inverse[:3, 3]]

    start = np.r_[
        parameters(pose1),
        parameters(pose2),
        np.log(k2[0, 0]),
        np.log(k2[1, 1]),
        k2[0, 2],
        k2[1, 2],
        *[c["point"][:2] for c in caps],
    ]
    points1 = np.c_[a["object_xy"][a["indices"]], np.zeros(len(a["indices"]))]
    pixels1 = a["pixels"]
    if a.get("outline") is not None:
        points1 = np.vstack([points1, np.c_[PLANE[:4], np.zeros(4)]])
        pixels1 = np.vstack([pixels1, a["outline"]])
    points2 = np.c_[b["object_xy"][b["indices"]], np.zeros(len(b["indices"]))]

    def unpack(x):
        matrix = np.array(
            [[np.exp(x[12]), 0, x[14]], [0, np.exp(x[13]), x[15]], [0, 0, 1.0]]
        )
        elevated = np.array(
            [
                np.r_[x[16 + 2 * i : 18 + 2 * i], c["height_m"]]
                for i, c in enumerate(caps)
            ]
        )
        return matrix, elevated

    def project(points, x, view, matrix):
        offset = 0 if view == 0 else 6
        return cv2.projectPoints(
            points, x[offset : offset + 3], x[offset + 3 : offset + 6], matrix, None
        )[0].reshape(-1, 2)

    def residual(x):
        matrix, elevated = unpack(x)
        selected = [i for i in range(2) if i != omit]
        priors = [
            (x[14] - size[0] / 2) / (size[0] * 0.07),
            (x[15] - size[1] / 2) / (size[1] * 0.07),
            (x[12] - x[13]) / 0.35,
        ]
        for point, cap in zip(elevated, caps):
            direction = PLANE[cap["corner"]] - PLANE[:4].mean(0)
            direction /= np.linalg.norm(direction)
            delta = point[:2] - PLANE[cap["corner"]]
            priors.extend(
                [
                    (direction[0] * delta[1] - direction[1] * delta[0]) / 0.02,
                    min(0.0, delta @ direction) / 0.01,
                ]
            )
        return np.r_[
            (project(points1, x, 0, k1) - pixels1).ravel(),
            (project(points2, x, 1, matrix) - b["pixels"]).ravel(),
            (
                project(elevated, x, 0, k1) - np.array([c["pixel"] for c in caps])
            ).ravel(),
            (
                project(elevated[selected], x, 1, matrix)
                - np.array([other[i]["pixel"] for i in selected])
            ).ravel(),
            priors,
        ]

    centres = np.concatenate([PLANE[c["corner"]] for c in caps])
    lower = np.r_[
        np.full(12, -np.inf),
        np.log(size[0] * 0.3),
        np.log(size[0] * 0.3),
        size[0] * 0.35,
        size[1] * 0.35,
        centres - 0.1,
    ]
    upper = np.r_[
        np.full(12, np.inf),
        np.log(size[0] * 4),
        np.log(size[0] * 4),
        size[0] * 0.65,
        size[1] * 0.65,
        centres + 0.1,
    ]
    if freeze_intrinsics:
        lower[12:16] = start[12:16] - 1e-8
        upper[12:16] = start[12:16] + 1e-8
    start = np.clip(start, lower + 1e-10, upper - 1e-10)
    fit = least_squares(
        residual, start, bounds=(lower, upper), loss="soft_l1", f_scale=2, max_nfev=350
    )
    matrix, elevated = unpack(fit.x)
    poses = []
    for offset in (0, 6):
        inverse = np.eye(4)
        inverse[:3, :3] = cv2.Rodrigues(fit.x[offset : offset + 3])[0]
        inverse[:3, 3] = fit.x[offset + 3 : offset + 6]
        poses.append(np.linalg.inv(inverse))
    error1 = np.linalg.norm(project(points1, fit.x, 0, k1) - pixels1, axis=1)
    error2 = np.linalg.norm(project(points2, fit.x, 1, matrix) - b["pixels"], axis=1)
    cap_errors = np.linalg.norm(
        project(elevated, fit.x, 1, matrix) - np.array([c["pixel"] for c in other]),
        axis=1,
    )
    return poses[0], poses[1], matrix, error1, error2, elevated, cap_errors


def _base_frame(config):
    from .test_bed import corners

    bed = corners(config, inset=False)
    transform = np.eye(4)
    if bed is not None:
        transform[:3, 0] = (bed[1] - bed[0]) / np.linalg.norm(bed[1] - bed[0])
        transform[:3, 1] = (bed[3] - bed[0]) / np.linalg.norm(bed[3] - bed[0])
        transform[:3, 2] = np.cross(transform[:3, 0], transform[:3, 1])
        transform[:3, 3] = bed[0]
    return transform, bed is not None


def calibrate(primary, secondary, intrinsics, config, progress=lambda text: None):
    cv2.setRNGSeed(101)
    progress("Detecting blue paper junctions")
    first = paper_hypotheses(primary)
    second = None
    k1 = camera_matrix(intrinsics)
    # A fixed initializer prevents calibration history from changing the fit.
    focal = secondary.shape[1] * 0.8
    k2 = np.array(
        [
            [focal, 0, secondary.shape[1] / 2],
            [0, focal, secondary.shape[0] / 2],
            [0, 0, 1.0],
        ],
        float,
    )
    base, registered = _base_frame(config)
    prior = config.get("T_base_camera")
    primary_fits = []
    for a in first:
        try:
            object_points = np.c_[
                a["object_xy"][a["indices"]], np.zeros(len(a["indices"]))
            ]
            image_points = a["pixels"]
            if a.get("outline") is not None:
                object_points = np.vstack(
                    [object_points, np.c_[PLANE[:4], np.zeros(4)]]
                )
                image_points = np.vstack([image_points, a["outline"]])
            pose, _, error = _pose(
                object_points,
                image_points,
                k1,
                (primary.shape[1], primary.shape[0]),
            )
            change = (
                0
                if prior is None
                else np.linalg.norm((base @ pose)[:3, :3] - np.asarray(prior)[:3, :3])
            )
            primary_fits.append((float(error.mean()) + change, a, pose, error))
        except (ValueError, cv2.error):
            continue
    if not primary_fits:
        raise ValueError("Primary camera: the detected paper cannot fit its intrinsics")
    progress("Finding 85.725 mm and 63.5 mm column tops")
    best = None
    solutions = []
    for score1, a, pose1, error1 in sorted(primary_fits, key=lambda r: r[0])[:4]:
        pairs = columns(primary, a, pose1, k1)
        second = paper_hypotheses(secondary, inset=a["inset"])
        for caps in pairs:
            for b in second:
                try:
                    pose2, initial_k2, _ = _pose(
                        np.c_[
                            b["object_xy"][b["indices"]], np.zeros(len(b["indices"]))
                        ],
                        b["pixels"],
                        k2,
                        (secondary.shape[1], secondary.shape[0]),
                        True,
                    )
                    other = columns(secondary, b, pose2, initial_k2, caps[0]["corner"])
                    for cap2 in other:
                        points = np.vstack(
                            [
                                np.c_[
                                    b["object_xy"][b["indices"]],
                                    np.zeros(len(b["indices"])),
                                ],
                                [p["point"] for p in caps],
                            ]
                        )
                        pixels = np.vstack([b["pixels"], [p["pixel"] for p in cap2]])
                        fitted2, fitted_k2, error2 = _pose(
                            points,
                            pixels,
                            initial_k2,
                            (secondary.shape[1], secondary.shape[0]),
                            True,
                        )
                        score = (
                            score1
                            + float(error2.mean())
                            + 0.75 * (18 - len(a["indices"]) - len(b["indices"]))
                        )
                        solutions.append(
                            (
                                score,
                                a,
                                b,
                                pose1,
                                fitted2,
                                fitted_k2,
                                error1,
                                error2,
                                caps,
                                cap2,
                            )
                        )
                        if best is None or score < best[0]:
                            best = (
                                score,
                                a,
                                b,
                                pose1,
                                fitted2,
                                fitted_k2,
                                error1,
                                error2,
                                caps,
                                cap2,
                            )
                except (ValueError, cv2.error):
                    continue
    if best is None:
        raise ValueError(
            "Columns: cannot match the three-cross tall top and one-cross short top at opposite outside corners in both views"
        )
    progress("Jointly fitting both cameras and diagonal column positions")
    joint = []
    identities = set()
    for solution in sorted(solutions, key=lambda r: r[0]):
        _, a, b, pose1, pose2, kk, error1, error2, caps, other = solution
        identity = tuple(
            np.round(
                np.r_[
                    a["grid"][0],
                    *[c["pixel"] for c in caps],
                    *[c["pixel"] for c in other],
                ],
                1,
            )
        )
        if identity in identities:
            continue
        identities.add(identity)
        caps, other = deepcopy(caps), deepcopy(other)
        refine_cap_pixels(primary, secondary, pose1, pose2, k1, kk, caps, other)
        fitted = _joint_fit(
            a,
            b,
            pose1,
            pose2,
            k1,
            kk,
            caps,
            other,
            (secondary.shape[1], secondary.shape[0]),
        )
        p1, p2, kk, e1, e2, elevated, cap_error = fitted
        if min(p1[2, 3], p2[2, 3]) <= 0.08:
            continue
        score = float(np.mean(e1) + np.mean(e2) + np.mean(cap_error)) + 0.75 * (
            18 - len(a["indices"]) - len(b["indices"])
        )
        if prior is not None:
            score += 0.25 * np.linalg.norm(
                (base @ p1)[:3, :3] - np.asarray(prior)[:3, :3]
            )
        joint.append((score, a, b, p1, p2, kk, e1, e2, caps, other, elevated))
        if len(joint) >= 8:
            break
    if not joint:
        raise ValueError("RGB joint fit could not recover cameras above the paper")
    _, a, b, pose1, pose2, k2, error1, error2, caps, other, elevated = min(
        joint, key=lambda r: r[0]
    )
    for cap, point in zip(caps, elevated):
        cap["point"] = point
    progress("Checking each elevated column against the other references")
    holdout = []
    for leave in range(2):
        fitted = _joint_fit(
            a,
            b,
            pose1,
            pose2,
            k1,
            k2,
            caps,
            other,
            (secondary.shape[1], secondary.shape[0]),
            omit=leave,
            freeze_intrinsics=True,
        )
        holdout.append(float(fitted[-1][leave]))
    primary_cap_error = np.linalg.norm(
        _project(elevated, pose1, k1) - np.array([c["pixel"] for c in caps]), axis=1
    )
    secondary_cap_error = np.linalg.norm(
        _project(elevated, pose2, k2) - np.array([c["pixel"] for c in other]), axis=1
    )
    # Intrinsics and column XY are estimated from these references together.
    # Leave-one-column-out removes part of the calibration target and is a
    # sensitivity diagnostic, not an independent unseen-reference test.
    fitted_max = float(
        max(
            error1.max(),
            error2.max(),
            primary_cap_error.max(),
            secondary_cap_error.max(),
        )
    )
    residuals = np.r_[error1, error2, primary_cap_error, secondary_cap_error]
    rms = float(np.sqrt(np.mean(residuals**2)))
    inliers = int(np.count_nonzero(residuals <= 8))
    # Robust fitting tolerates isolated noisy hand-drawn references.
    passed = bool(rms <= 4 and inliers / len(residuals) >= 0.9)
    world_corners = np.c_[PLANE[:4], np.zeros(4)] @ base[:3, :3].T + base[:3, 3]
    primary_pose, secondary_pose = base @ pose1, base @ pose2
    bed = dict(
        corners_base_m=world_corners.tolist(),
        corner_pixels=a["grid"][:4].tolist(),
        dimensions_m=[WIDTH, HEIGHT],
        inset_m=(config.get("test_bed") or {}).get("inset_m", 0.02),
        clearance_margin_m=0.003,
        reprojection_error_px=error1.tolist(),
        validation_warnings=[],
    )
    result = dict(
        schema=2,
        camera_only=not registered,
        source="automatic blue A4 and two elevated columns",
        calibrated_unix_s=time.time(),
        validation_passed=passed,
        metric_3d_validated=passed,
        automatic_metric_3d_validated=passed,
        primary_pixels=a["grid"][:4].tolist(),
        secondary_pixels=b["grid"][:4].tolist(),
        primary_bed=bed,
        corners_base_m=world_corners.tolist(),
        T_base_camera=secondary_pose.tolist(),
        primary_camera_refinement=dict(
            T_base_camera=primary_pose.tolist(), rotation_change_deg=0
        ),
        intrinsics=dict(
            fx=float(k2[0, 0]),
            fy=float(k2[1, 1]),
            ppx=float(k2[0, 2]),
            ppy=float(k2[1, 2]),
        ),
        image_size=[secondary.shape[1], secondary.shape[0]],
        H_secondary_paper=b["H"].tolist(),
        matched_paper_marks=[len(a["indices"]), len(b["indices"])],
        paper_points=[
            dict(ids=view["indices"].tolist(), pixels=view["pixels"].tolist())
            for view in (a, b)
        ],
        reference_grid_base_m=(
            np.c_[a["object_xy"], np.zeros(9)] @ base[:3, :3].T + base[:3, 3]
        ).tolist(),
        fit_rms_px=rms,
        fit_inlier_count=inliers,
        fit_reference_count=len(residuals),
        primary_reprojection_px=error1.tolist(),
        secondary_reprojection_px=error2.tolist(),
        heldout_column_error_px=holdout,
        column_reprojection_px=[
            primary_cap_error.tolist(),
            secondary_cap_error.tolist(),
        ],
        column_check_definition="leave-one-column-out sensitivity with jointly estimated intrinsics fixed; not independent validation",
        validation_scope="fitted paper and known-height references",
        independent_3d_validation=False,
        columns=[
            dict(
                height_m=c["height_m"],
                corner=c["corner"],
                crosses=c["crosses"],
                paper_xyz_m=c["point"].tolist(),
                base_xyz_m=(base[:3, :3] @ c["point"] + base[:3, 3]).tolist(),
                primary_pixel=c["pixel"].tolist(),
                secondary_pixel=d["pixel"].tolist(),
            )
            for c, d in zip(caps, other)
        ],
        robot_registration_preserved=registered,
        depth_used=False,
        intrinsics_assumptions="RealSense supplied intrinsics; webcam fx/fy and principal point refined; zero distortion",
        pose_validation=f"RGB marks {len(a['indices'])}/{len(b['indices'])}; RMS {rms:.1f} px, max {fitted_max:.1f} px",
        validation_warnings=[]
        if passed
        else [
            "Paper/column fit lacks 90% inliers at 8 px or RMS exceeds 4 px; candidate retained for review"
        ],
    )
    return result


def apply_result(config, result):
    if not result.get("validation_passed"):
        raise ValueError(
            result.get("pose_validation", "Automatic calibration check failed")
        )
    updated = deepcopy(config)
    updated["T_base_camera"] = result["primary_camera_refinement"]["T_base_camera"]
    updated["test_bed"] = deepcopy(result["primary_bed"])
    updated["secondary_camera_calibration"] = deepcopy(result)
    # Camera geometry does not certify motor mapping, joint zeros or tool offset.
    return updated


def debug_image(image, result, view=0):
    """Draw only algorithm-produced detections, for operator review."""
    image = np.asarray(image).copy()
    pixels = result["primary_pixels"] if view == 0 else result["secondary_pixels"]
    cv2.polylines(image, [np.int32(pixels)], True, (40, 220, 170), 2)
    for index, pixel in enumerate(pixels):
        point = tuple(np.rint(pixel).astype(int))
        cv2.circle(image, point, 4, (40, 220, 170), 1)
        cv2.putText(
            image,
            str(index + 1),
            point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    labels = ["L1", "L2", "L3", "L4", "T1", "T2", "T3", "T4", "+"]
    for index, pixel in zip(
        (result.get("paper_points") or [{}, {}])[view].get("ids", []),
        (result.get("paper_points") or [{}, {}])[view].get("pixels", []),
    ):
        point = tuple(np.rint(pixel).astype(int))
        cv2.circle(image, point, 4, (90, 180, 255), 1)
        cv2.putText(
            image,
            labels[index],
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    for column in result["columns"]:
        point = tuple(
            np.rint(
                column["primary_pixel"] if view == 0 else column["secondary_pixel"]
            ).astype(int)
        )
        cv2.drawMarker(image, point, (255, 170, 70), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(
            image,
            f"{column['height_m'] * 1000:.1f} mm",
            (point[0] + 8, point[1] + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return image


def capture_pair(config, timeout=10):
    """Warm up the cameras and collect RGB only; never connect a motor bus."""
    from .camera import RealSense
    from .webcam import Webcam

    primary = secondary = None
    try:
        primary = RealSense(config.get("camera_serial"))
        secondary = Webcam(config.get("secondary_camera") or {"name": "Brio"})
        started = time.monotonic()
        deadline = started + timeout
        frames = []
        last_stamp = -np.inf
        intrinsics = None
        while time.monotonic() < deadline and len(frames) < 3:
            rgb, _, intr = primary.read()
            second = secondary.read()
            if (
                time.monotonic() - started < 2
                or second is None
                or second[1] <= last_stamp
                or min(np.std(rgb), np.std(second[0])) <= 5
            ):
                continue
            frames.append((rgb, second[0]))
            last_stamp = second[1]
            intrinsics = {key: getattr(intr, key) for key in ("fx", "fy", "ppx", "ppy")}
        if len(frames) < 3:
            raise ValueError(
                "Fresh RGB pair unavailable; check webcam exposure and both camera connections"
            )
        return [
            np.median(np.stack([f[i] for f in frames]), axis=0).astype(np.uint8)
            for i in range(2)
        ], intrinsics
    finally:
        if secondary is not None:
            secondary.close()
        if primary is not None:
            primary.close()


def main():
    import argparse
    import json
    from pathlib import Path

    from PIL import Image

    from .calibration_session import write_json
    from .config import load_config
    from .multiview import primary_signature

    parser = argparse.ArgumentParser(
        description="Automatic RGB paper/column calibration; no motor access"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/local.json"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--secondary", type=Path)
    parser.add_argument("--intrinsics", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/deskbuddy/field-calibration/latest")
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.live:
        images, intrinsics = capture_pair(config)
    else:
        if not all((args.primary, args.secondary, args.intrinsics)):
            parser.error("Provide --live or --primary, --secondary and --intrinsics")
        images = [
            np.asarray(Image.open(path).convert("RGB"))
            for path in (args.primary, args.secondary)
        ]
        intrinsics = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "primary-intrinsics.json", intrinsics)
    for index, image in enumerate(images):
        Image.fromarray(image).save(args.output / f"rgb-{index}.png")
    result = calibrate(*images, intrinsics, config, progress=print)
    write_json(args.output / "candidate.json", result)
    for index, image in enumerate(images):
        Image.fromarray(debug_image(image, result, index)).save(
            args.output / f"detected-{index}.png"
        )
    print(result["pose_validation"])
    if args.apply:
        updated = apply_result(config, result)
        updated["secondary_camera_calibration"]["primary_signature"] = (
            primary_signature(updated)
        )
        write_json(args.output / "previous-config.json", config)
        write_json(args.config, updated)
        print(
            "Saved both camera poses and the metric paper/column scene. No motor interface used."
        )
    return 0 if result["validation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
