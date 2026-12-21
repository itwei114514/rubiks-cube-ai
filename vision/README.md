# Vision face recognizer

## Current production recognizer: direct 3x3 color statistics

The mobile UI displays a square 3x3 guide over the live rear-camera image. The
user places the nine physical stickers in the nine guide cells and takes a
photo. `vision/grid_color.py` then:

1. locates the bright/saturated cube component;
2. maps the component to a 3x3 grid;
3. classifies every usable pixel in the inner two-thirds of each sticker using
   HSV rules plus a red/orange green-ratio check;
4. takes the pixel-vote mode for each cell;
5. reports a consistency value and geometry/quality diagnostics.

No neural network or checkpoint is loaded by the web recognition endpoint. On
the six supplied real photographs this recognizer produced 54/54 correct cells
and 6/6 exact faces. Logos, white plastic seams, shadows and moderate
perspective are handled by pixel voting rather than a single point sample.

The original `CheckerLatticeNet` remains in this directory as legacy research
code and for dataset/model experiments. It is no longer on the main web import
path.

## Legacy CheckerLatticeNet research pipeline

The model was designed for recognizing one 3x3 cube face in a constrained
synthetic capture scenario:

- one complete face;
- nearly frontal view;
- black-to-light-gray paper backgrounds with texture, reflections, and shadows;
- black-gap, gapless, and light-seam cube geometries;
- multiple nearby color palettes plus matte/gloss and rounded/square tile variants;
- standard six-color scheme `URFDLB`.

No pretrained model or pretrained weight is used. The main model has 1,380,679
parameters.

## Capture protocol

Every face is photographed separately, nearly frontal and fully visible. The
resulting 3x3 grid must use the same observer-facing orientation as the project's
`URFDLB` Kociemba facelet order:

| Face | Hold the cube so that the photo is oriented as |
|---|---|
| U | B/blue at the top, F/green at the bottom |
| R | U/white at the top, F/green on the left |
| F | U/white at the top |
| D | F/green at the top, B/blue at the bottom |
| L | U/white at the top, F/green on the right |
| B | U/white at the top, R/red on the left |

The web UI shows these directions beside each capture card and allows a
clockwise 90-degree rotation before review. It also highlights low-confidence
cells so the user can correct an individual sticker.

This is a standard six-color scheme: U white, R red, F green, D yellow,
L orange, B blue. Non-standard center-color schemes are intentionally rejected
by the basic version instead of being silently solved with a wrong convention.

## Generate the 30k dataset

```powershell
python vision\synthetic_dataset.py `
  --out data\cube_faces_synthetic_30k_v3 `
  --total 30000 --train 24000 --val 3000 --test 3000 `
  --image-size 256 --workers 12
```

The generator uses the existing legal cube-state engine. Each image gets exact
row-major labels from `c0` through `c8`. Splits are grouped by underlying cube
state.

Output:

```text
data/cube_faces_synthetic_30k_v3/
  train.csv  val.csv  test.csv  metadata.json
  train/00000.jpg ...
  val/00000.jpg ...
  test/00000.jpg ...
```

## Train

```powershell
python vision\train.py `
  --data-root data\cube_faces_synthetic_30k_v3 `
  --epochs 30 --batch-size 64 --workers 8
```

Checkpoints are written to `ckpt/vision_v3/`. Training metrics are written to
`logs/vision_v3/train.csv`.

## Predict one face

```powershell
python vision\predict.py `
  --image data\cube_faces_synthetic_30k_v3\test\00000.jpg `
  --ckpt ckpt\vision_v3\checker_lattice_best.pt
```

The output contains the row-major face string, 3x3 grid, and per-cell confidence.

The legacy inference helper uses `vision/inference.py`, which loads the
checkpoint once, handles EXIF orientation, supports 90-degree rotation and
adds lightweight blur/brightness/contrast diagnostics. `predict.py` uses this
implementation; the web service does not.

## Six-image pipeline without the web UI

The complete import pipeline is reusable as a command-line tool:

```powershell
python vision\import_faces.py `
  --u path\to\u.jpg --r path\to\r.jpg --f path\to\f.jpg `
  --d path\to\d.jpg --l path\to\l.jpg --b path\to\b.jpg `
  --output logs\import_result.json
```

Add `--rotate R=90` for a face that must be turned clockwise before recognition.
The command:

1. runs the single-face recognizer on all six images;
2. rotates and normalizes each 3x3 grid;
3. assembles U, R, F, D, L, B into a 54-character facelet string;
4. checks color counts and centers;
5. checks edge identity, edge flip, corner identity, corner twist and
   permutation parity;
6. exits with code `2` if the physical state is invalid.

## Web and phone trial

Start the server from the project virtual environment:

```powershell
python server.py
```

The server listens on `0.0.0.0:8000` by default. The terminal prints both
`http://127.0.0.1:8000` and a LAN URL such as
`http://192.168.1.20:8000`. A phone on the same Wi-Fi network can open the LAN
URL directly. If Windows Firewall asks, allow Python on the private network.

Over HTTPS, the mobile page opens a live rear camera with `getUserMedia`. A
square 3x3 overlay guides the user; only the square camera frame, without the
overlay lines, is sent to the server. A system camera/photo picker remains as a
fallback for denied permissions or non-HTTPS LAN access.

Relevant API endpoints:

- `POST /api/vision/recognize_grid`: multipart square-face upload plus optional
  face and rotation, returning editable cells, color consistency and quality
  diagnostics. `POST /api/vision/recognize` is an alias.
- `POST /api/validate_facelet`: strict whole-cube validation.
- `POST /api/solve_facelet`: strict validation followed by the existing AI
  solver.
- `GET /api/network`: LAN URLs shown by the desktop page.

## Physical orientation calibration

The repository does not contain real photographs of a physical cube, so the
orientation convention must be confirmed once with the cube in hand:

1. Apply `R U R' U'` to a solved cube.
2. Photograph all six faces using the table above.
3. Click **3D Preview** and compare every face with the physical cube.
4. If a face is reflected/rotated, use that face card's **Rotate 90°** button.
5. Click **用已知状态自动比对六面** to compare all 54 recognized cells
   automatically with the expected pattern.
6. Confirm that the solver's animation returns the 3D cube to the solved state.

Opening `/?demo=1` loads a known `R U R' U'` state without requiring photos;
this is useful for checking the installed UI and face mapping.

## Tests

```powershell
python -m unittest vision.tests.test_pipeline -v
```
