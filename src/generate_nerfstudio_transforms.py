"""Generate transforms.json for NeRFstudio from camera calibration."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def list_images(image_folder: Path):
    exts = {".jpg", ".jpeg", ".png"}
    if not image_folder.exists():
        return []
    images = []
    for img in image_folder.iterdir():
        if img.is_file() and img.suffix.lower() in exts:
            images.append(img)
    return images


def build_image_index(image_folder: Path, orientation: str):
    image_index = {}
    for img_path in list_images(image_folder):
        key = img_path.name.lower()
        if orientation != "any":
            img = read_image(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            is_landscape = w > h
            if orientation == "landscape" and not is_landscape:
                continue
            if orientation == "portrait" and is_landscape:
                continue
        image_index[key] = img_path
    return image_index


def opencv_to_opengl_transform(R_opencv, t_opencv):
    """Convert OpenCV pose to OpenGL/NeRFstudio format."""
    flip_yz = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    R_opengl = R_opencv @ flip_yz
    transform = np.eye(4)
    transform[:3, :3] = R_opengl
    transform[:3, 3] = t_opencv.reshape(3)
    return transform


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_if_needed(src: Path, dst: Path) -> None:
    if dst.exists():
        try:
            if dst.stat().st_size == src.stat().st_size:
                return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transforms.json for NeRFstudio.")
    parser.add_argument("--dataset", default="dataset_2", help="Dataset name (used for defaults).")
    parser.add_argument("--calib", default=None, help="Calibration YAML file.")
    parser.add_argument("--poses", default=None, help="Camera poses NPZ file.")
    parser.add_argument("--images", default=None, help="Images folder.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output dataset folder (default: dataset name uppercased).",
    )
    parser.add_argument(
        "--orientation",
        choices=["any", "landscape", "portrait"],
        default="any",
        help="Filter by image orientation before adding frames.",
    )
    args = parser.parse_args()

    calib_path = Path(args.calib or f"calibration_{args.dataset}.yaml")
    poses_path = Path(args.poses or f"camera_poses_{args.dataset}.npz")
    if args.images:
        images_path = Path(args.images)
    else:
        default_images = Path(args.dataset) / "images"
        images_path = default_images if default_images.exists() else Path(args.dataset)
    output_dir = Path(args.output_dir or args.dataset)
    images_out_dir = output_dir / "images"
    out_path = output_dir / "transforms.json"

    with open(calib_path, "r") as f:
        calib = yaml.safe_load(f)

    camera_matrix = np.array(calib["camera_matrix"], dtype=float)
    dist_coeffs = np.array(calib["dist_coeff"], dtype=float).reshape(-1)
    image_size = calib["image_size"]

    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    w, h = image_size
    if dist_coeffs.size < 5:
        raise ValueError("dist_coeff must contain at least 5 values.")
    k1, k2, p1, p2, k3 = dist_coeffs[:5]

    poses_data = np.load(str(poses_path), allow_pickle=True)
    camera_poses = poses_data["camera_poses"].tolist()

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": float(fx), "fl_y": float(fy),
        "cx": float(cx), "cy": float(cy),
        "w": int(w), "h": int(h),
        "k1": float(k1), "k2": float(k2), "k3": float(k3),
        "p1": float(p1), "p2": float(p2),
        "frames": []
    }

    image_index = build_image_index(images_path, args.orientation)
    ensure_dir(images_out_dir)

    missing = 0
    for pose_data in camera_poses:
        filename = pose_data.get("filename")
        if not filename:
            continue
        img_path = image_index.get(filename.lower())
        if img_path is None:
            missing += 1
            continue
        R = np.array(pose_data["R"], dtype=float)
        t = np.array(pose_data["t"], dtype=float).reshape(3)
        transform_matrix = opencv_to_opengl_transform(R, t)
        copy_if_needed(img_path, images_out_dir / img_path.name)
        transforms["frames"].append({
            "file_path": f"images/{img_path.name}",
            "transform_matrix": transform_matrix.tolist()
        })

    if len(transforms["frames"]) == 0:
        print("Warning: no frames were added. Check image extensions/orientation and dataset paths.")
    if missing > 0:
        print(f"Warning: {missing} pose entries had no matching image on disk.")

    with open(out_path, "w") as f:
        json.dump(transforms, f, indent=2)


if __name__ == "__main__":
    main()
