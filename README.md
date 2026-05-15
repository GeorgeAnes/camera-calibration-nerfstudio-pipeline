# Camera Calibration and NeRFStudio Transform Pipeline

Python pipeline for ArUco-board camera calibration, camera pose estimation, pose visualization, and NeRFStudio `transforms.json` generation.

## Problem

NeRF and 3D reconstruction workflows need reliable camera intrinsics, camera poses, and scene metadata. This project builds the calibration and conversion steps needed to move from calibrated images to a NeRFStudio-compatible dataset format.

## Methods

- ArUco marker detection with OpenCV
- Custom board geometry with known 3D marker coordinates
- Camera intrinsic calibration
- Camera pose estimation using Zhang-style planar calibration geometry
- OpenCV-to-OpenGL transform conversion for NeRFStudio
- Static and interactive camera-pose visualization

## Example Outputs

Raw calibration images are intentionally omitted. The repository includes selected derived outputs and pose visualizations.

![Camera pose top view](figures/dataset_1/top_view.png)

![Camera pose side view](figures/dataset_1/side_view_x.png)

## How to Run

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Run calibration with your own local images:

```powershell
python src\calibrate_aruco_v2.py
```

Generate NeRFStudio transforms from local calibration outputs:

```powershell
python src\generate_nerfstudio_transforms.py --dataset dataset_1 --images path\to\images --output-dir nerfstudio_dataset
```

## Repository Structure

```text
src/                 Calibration, pose estimation, visualization, and conversion scripts
examples/outputs/    Small selected calibration and transform outputs
figures/             Camera-pose visualizations
data/                Data availability notes only
```

## Technologies

Python, OpenCV, NumPy, PyYAML, Plotly, camera calibration, ArUco markers, NeRFStudio.

## Data Availability

The raw image folders are not included because they are large and not necessary for public review. The included files are derived examples only.

## Status and Limitations

Curated public portfolio version. The code expects local calibration images for a full run.

