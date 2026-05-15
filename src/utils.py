import cv2
from pathlib import Path
import numpy as np
from tqdm import tqdm
import yaml


def load_images(images_path):
    if isinstance(images_path, str):
        images_path = Path(images_path)
    img_list = []
    # Use set to avoid duplicates from case-insensitive matching on Windows
    calib_fnms_set = set()
    for ext in ['*.jpg', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
        calib_fnms_set.update(images_path.glob(ext))
    calib_fnms = sorted(list(calib_fnms_set))
    if len(calib_fnms) == 0:
        print(f"No images found in {images_path}, you need some photos first!")
        return [], [], 0, 0
    h, w = 0, 0
    for idx, fn in enumerate(calib_fnms):
        img = cv2.imdecode(np.fromfile(str(fn), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            img_list.append(img)
            if idx == 0:
                h, w, _ = img.shape
    print(f"{len(img_list)} images found")
    return img_list, calib_fnms, h, w


def detect_markers_in_images(img_list, detector, board_custom, valid_ids):
    object_points_list = []
    image_points_list = []
    valid_images = []
    for idx, im in enumerate(tqdm(img_list, desc="Processing images")):
        img_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(img_gray)
        if ids is not None and len(ids) > 0:
            valid_corners = []
            valid_ids_detected = []
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in valid_ids:
                    valid_corners.append(corners[i])
                    valid_ids_detected.append(marker_id)
            valid_corners = tuple(valid_corners)
            valid_ids_detected = np.array(valid_ids_detected).reshape(-1, 1)
            obj_pts, img_pts = board_custom.matchImagePoints(valid_corners, valid_ids_detected)
            if obj_pts is not None and len(obj_pts) > 3:
                object_points_list.append(obj_pts)
                image_points_list.append(img_pts)
                valid_images.append(idx)

    print(f"Average points per image: {sum(len(p) for p in object_points_list)/len(object_points_list):.1f}")
    return object_points_list, image_points_list, valid_images


def calibrate_and_save(object_points_list, image_points_list, w, h, valid_ids, output_file="calibration_custom_new.yaml"):
    print("Estimating camera intrinsic matrix K")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points_list, image_points_list, (w, h), None, None
    )
    
    data = {
        'camera_matrix': mtx.tolist(),
        'dist_coeff': dist.tolist(),
        'reprojection_error': float(ret),
        'image_size': [int(w), int(h)],
        'board_type': 'custom_outer_markers',
        'num_markers': int(len(valid_ids)),
        'marker_ids': valid_ids.tolist()
    }
    
    with open(output_file, "w") as f:
        yaml.dump(data, f)
    
    return mtx