# Automatic camera calibration

Press **Auto cameras** in the main toolbar. It works independently of arm calibration and never opens a motor interface. **Calibrate views** remains available for manual alignment.

## Reference layout

- A fixed A4 sheet, 210 × 297 mm.
- Blue L marks at its corners, T marks at its edge midpoints, and a center cross. Small consistent insets are estimated from the detected paper boundary.
- A column with three top crosses, height **85.725 mm**.
- A column with one top cross, height **63.5 mm**, outside the diagonally opposite corner.

The columns may sit slightly outside the sheet. Their horizontal offsets are estimated; their centers are not forced to coincide with the paper corners or an exact mathematical diagonal. Keep the cap surfaces visible and the sheet fixed. The routine can use a partially visible paper outline when sufficient marks establish its geometry.

## Automatic workflow

1. Collect three fresh RGB pairs, allowing a black webcam startup frame to clear.
2. Detect ink with adaptive color/contrast handling. Fit line junctions with L/T/+ shape cues, paper contours and straight edges. Edge-midpoint T marks provide an alternate homography when a corner is cropped.
3. Detect light cap surfaces and ink groups, evaluate opposite-corner correspondences, and refine cap matches with height-plane image rectification and OpenCV template matching.
4. Fit both camera poses, webcam focal lengths/principal point, and column XY offsets jointly. RealSense-provided intrinsics and known physical dimensions establish scale. Depth pixels are not used.
5. Check fitted reference residuals. Successful results are saved atomically, with the previous settings backed up. Failure retains the previous calibration and reports the specific detection or fit problem.
6. Refresh both camera projections, the paper and reference-column stems in the 3D scene. Detected references are briefly drawn on both RGB views. Pending motion previews are cleared.

The fit requires at least 90% of reference residuals within 8 px and overall RMS within 4 px. Robust fitting downweights isolated noisy references; the maximum residual is still reported. These are image consistency checks, not a claim of millimetre accuracy. Leave-one-column-out sensitivity is recorded separately; intrinsics and column offsets are estimated jointly, so that diagnostic is not an independent validation target.

## Coordinates and scope

The existing paper-to-robot-base registration is retained. Paper and columns alone do not identify an unmarked robot base, joint zeros or tool offset. Automatic camera calibration does not mark an uncalibrated arm as calibrated. If no prior paper/base registration exists, the fit uses paper-local coordinates and still requires robot registration before meaningful arm execution.

The 3D reference stems show the measured heights and fitted positions. They are calibration references, not measured collision volumes for the printed columns. Camera intrinsics are fitted without lens distortion; a full intrinsic/distortion calibration remains useful for precision over the entire image.

## Files and command line

Each UI run saves its candidate and annotated detections under ignored `runs/deskbuddy/field-calibration/<timestamp>/`. Calibration backups stay under ignored `runs/calibration-backups/`. The live hardware images and machine configuration are not committed.

The same pipeline can run directly:

```powershell
python -m deskbuddy.field_calibration --config configs/local.json --live --apply
```

Or validate existing images without accessing hardware:

```powershell
python -m deskbuddy.field_calibration --config configs/local.json --primary primary.png --secondary secondary.png --intrinsics primary-intrinsics.json --output runs/deskbuddy/field-calibration/replay
```

Add `--apply` to save a successful replay result. The output includes the primary intrinsics, raw RGB frames, annotated detections and a structured candidate with residuals and the validation scope. These commands do not enable torque or issue motor commands.
