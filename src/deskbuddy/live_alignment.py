"""Small RGB camera-drift estimates from the fixed, calibrated paper plane.

No motors, no depth and no replacement for base/tool calibration. The initial
paper must stay fixed. Occlusions are rejected by forward/backward tracking
and RANSAC; each estimate refers to the original keyframe, avoiding cumulative
frame-to-frame integration drift.
"""

import cv2
import numpy as np


def camera_matrix(intrinsics):
    def value(key):
        return (
            intrinsics[key]
            if isinstance(intrinsics, dict)
            else getattr(intrinsics, key)
        )

    return np.array(
        [[value("fx"), 0, value("ppx")], [0, value("fy"), value("ppy")], [0, 0, 1]],
        float,
    )


class PaperTracker:
    def __init__(self, image, pixels, world, transform, intrinsics):
        self.gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        self.pixels = np.asarray(pixels, float)
        self.world = np.asarray(world, float)
        self.transform = np.asarray(transform, float)
        self.k = camera_matrix(intrinsics)
        mask = np.zeros(self.gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, self.pixels.astype(np.int32), 255)
        # Erode the border to prefer ink/interior texture on the paper, rather
        # than table objects immediately outside it.
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        self.points = cv2.goodFeaturesToTrack(self.gray, 120, 0.015, 8, mask=mask)
        if self.points is None or len(self.points) < 12:
            raise ValueError(
                "Need more paper features: add distinct dark/blue marks around its edges"
            )
        self.candidates = []

    def update(self, image):
        result = self._estimate(image)
        if "T_base_camera" not in result:
            self.candidates.clear()
        return result

    def _estimate(self, image):
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        if gray.shape != self.gray.shape:
            return dict(
                accepted=False, reason="Camera resolution changed; realign views"
            )
        options = dict(winSize=(31, 31), maxLevel=3)
        points, ok, _ = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.points, None, **options
        )
        if points is None:
            return dict(accepted=False, reason="Paper tracking lost")
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, points, None, **options
        )
        if back is None:
            return dict(accepted=False, reason="Paper tracking lost")
        valid = (
            ok.ravel().astype(bool)
            & reverse.ravel().astype(bool)
            & (np.linalg.norm(back - self.points, axis=2).ravel() < 0.7)
        )
        if valid.sum() < 12:
            return dict(
                accepted=False, reason="Paper obscured or too few stable features"
            )
        original = self.points[valid].reshape(-1, 2)
        current = points[valid].reshape(-1, 2)
        homography, inliers = cv2.findHomography(original, current, cv2.RANSAC, 1.2)
        if homography is None or inliers.sum() < 12 or inliers.mean() < 0.65:
            return dict(accepted=False, reason="Paper features disagree")
        support = cv2.contourArea(
            cv2.convexHull(original[inliers.ravel().astype(bool)])
        )
        if support < cv2.contourArea(self.pixels.astype(np.float32)) * 0.18:
            return dict(
                accepted=False, reason="Features need to cover more of the paper"
            )
        pixels = cv2.perspectiveTransform(
            self.pixels[None].astype(np.float32), homography
        )[0]
        camera_world = np.linalg.inv(self.transform)
        rotation = cv2.Rodrigues(camera_world[:3, :3])[0]
        translation = camera_world[:3, 3].reshape(3, 1).copy()
        ok, rotation, translation = cv2.solvePnP(
            self.world,
            pixels.astype(float),
            self.k,
            None,
            rotation,
            translation,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return dict(accepted=False, reason="RGB camera pose fit failed")
        fitted = np.eye(4)
        fitted[:3, :3] = cv2.Rodrigues(rotation)[0]
        fitted[:3, 3] = translation.ravel()
        if (self.world @ fitted[:3, :3].T + fitted[:3, 3])[:, 2].min() <= 0:
            return dict(accepted=False, reason="Invalid camera pose")
        transform = np.linalg.inv(fitted)
        shift = float(np.linalg.norm(transform[:3, 3] - self.transform[:3, 3]))
        relative = transform[:3, :3] @ self.transform[:3, :3].T
        angle = float(
            np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        )
        if shift > 0.015 or angle > 3:
            return dict(
                accepted=False,
                reason="Camera or paper moved too far; use Calibrate views",
                shift_mm=shift * 1000,
            )
        self.candidates.append(transform)
        self.candidates = self.candidates[-3:]
        stable = (
            len(self.candidates) == 3
            and max(
                np.linalg.norm(t[:3, 3] - transform[:3, 3]) for t in self.candidates
            )
            < 0.0015
        )
        return dict(
            accepted=stable,
            reason="RGB alignment stable" if stable else "Checking RGB alignment",
            T_base_camera=transform.tolist(),
            pixels=pixels.tolist(),
            shift_mm=shift * 1000,
            angle_deg=angle,
            inliers=int(inliers.sum()),
        )


class LiveAlignment:
    def __init__(self):
        self.trackers = {}
        self.stamps = {}

    def update(self, config, views, idle=True):
        """Return candidate poses while busy; apply bounded updates only idle.

        ``views`` maps names to (RGB, timestamp, intrinsics). Callers must
        invalidate pending previews after a meaningful accepted pose change.
        Transforms remain session-local until the normal config save action.
        """
        from .test_bed import corners

        world = corners(config, inset=False)
        if world is None:
            return dict(changed=False, reason="Calibrate the paper first")
        changed, reports = False, {}
        for name, (image, stamp, intrinsics) in views.items():
            if stamp <= self.stamps.get(name, -np.inf):
                continue
            self.stamps[name] = stamp
            secondary = config.get("secondary_camera_calibration") or {}
            source = config if name == "primary" else secondary
            pixels = (
                config["test_bed"].get("corner_pixels")
                if name == "primary"
                else secondary.get("secondary_pixels")
            )
            transform = source.get("T_base_camera")
            if pixels is None or transform is None:
                reports[name] = dict(
                    accepted=False, reason="Save camera alignment first"
                )
                continue
            try:
                if name not in self.trackers:
                    self.trackers[name] = PaperTracker(
                        image, pixels, world, transform, intrinsics
                    )
                result = self.trackers[name].update(image)
                reports[name] = result
                if idle and result["accepted"]:
                    old, new = (
                        np.asarray(transform),
                        np.asarray(result["T_base_camera"]),
                    )
                    projected_shift = np.max(
                        np.linalg.norm(
                            np.asarray(result["pixels"]) - np.asarray(pixels), axis=1
                        )
                    )
                    if projected_shift < 1.0:
                        continue
                    if (
                        np.linalg.norm(new[:3, 3] - old[:3, 3]) > 0.001
                        or projected_shift > 1.5
                    ):
                        source["T_base_camera"] = result["T_base_camera"]
                        if name == "primary":
                            config["test_bed"]["corner_pixels"] = result["pixels"]
                        else:
                            secondary["secondary_pixels"] = result["pixels"]
                        changed = True
            except (ValueError, cv2.error) as exc:
                reports[name] = dict(accepted=False, reason=str(exc))
        return dict(changed=changed, views=reports, idle=idle, depth_used=False)
