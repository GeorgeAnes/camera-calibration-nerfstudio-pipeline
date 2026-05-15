import cv2
from cv2 import aruco
import numpy as np
from pathlib import Path
from zhang_method_v2 import calculate_pose_plane_zhang   
from utils import *

# Configure this path for the local calibration image folder.
IMAGES_PATH = "dataset_2/images"

root = Path(__file__).parent.absolute()
calib_imgs_path = root.joinpath(IMAGES_PATH)


# 3D marker corner coordinates for the custom ArUco calibration board.
marker_size = 4.2
gap = 0.57
step = marker_size + gap

obj_points_board = np.array(
    [
        [0.0, 0.0, 0.0],     #1
        [4.2, 0.0, 0.0],     #2
        [4.2, 4.2, 0.0],     #3
        [0.0, 4.2, 0.0],     #4 
        [4.77, 0.0, 0.0],    #5
        [8.97, 0.0, 0.0],    #6
        [8.97, 4.2, 0.0],    #7
        [4.77, 4.2, 0.0],    #8
        [9.54, 0.0, 0.0],    #9
        [13.74, 0.0, 0.0],   #10
        [13.74, 4.2, 0.0],   #11
        [9.54, 4.2, 0.0],    #12
        [14.31, 0.0, 0.0],   #13
        [18.51, 0.0, 0.0],   #14
        [18.51, 4.2, 0.0],   #15
        [14.31, 4.2, 0.0],   #16
        [0.0, 4.77, 0.0],    #17
        [4.2, 4.77, 0.0],    #18
        [4.2, 8.97, 0.0],    #19
        [0.0, 8.97, 0.0],    #20
        [14.31, 4.77, 0.0],  #21
        [18.51, 4.77, 0.0],   #22
        [18.51, 8.97, 0.0],   #23
        [14.31, 8.97, 0.0],   #24
        [0.0, 9.54, 0.0],  #25
        [4.2, 9.54, 0.0],  #26
        [4.2, 13.74, 0.0],  #27
        [0.0, 13.74, 0.0],  #28
        [14.31, 9.54, 0.0],  #29
        [18.51, 9.54, 0.0],  #30     
        [18.51, 13.74, 0.0],  #31
        [14.31, 13.74, 0.0],  #32
        [0.0, 14.31, 0.0],   #33
        [4.2, 14.31, 0.0],   #34
        [4.2, 18.51, 0.0],   #35
        [0.0, 18.51, 0.0],   #36
        [14.31, 14.31, 0.0],  #37
        [18.51, 14.31, 0.0],  #38
        [18.51, 18.51, 0.0],  #39 
        [14.31, 18.51, 0.0],  #40
        [0.0, 19.08, 0.0],    #41    
        [4.2, 19.08, 0.0],    #42
        [4.2, 23.28, 0.0],    #43
        [0.0, 23.28, 0.0],    #44   
        [4.77, 19.08, 0.0],   #45
        [8.97, 19.08, 0.0],   #46
        [8.97, 23.28, 0.0],   #47
        [4.77, 23.28, 0.0],   #48
        [9.54, 19.08, 0.0],   #49
        [13.74, 19.08, 0.0],  #50
        [13.74, 23.28, 0.0],  #51
        [9.54, 23.28, 0.0],   #52
        [14.31, 19.08, 0.0],  #53
        [18.51, 19.08, 0.0],  #54
        [18.51, 23.28, 0.0],  #55
        [14.31, 23.28, 0.0],  #56 
        ], dtype=np.float32) 

# Aruco marker detection
obj_points = obj_points_board.reshape(14, 4, 3)
valid_ids = np.array([0, 1, 2, 3, 4, 7, 8, 11, 12, 15, 16, 17, 18, 19])
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_1000)
arucoParams = aruco.DetectorParameters()
detector = aruco.ArucoDetector(aruco_dict, arucoParams)
board_custom = aruco.Board(obj_points, aruco_dict, valid_ids)

# Load images
img_list, calib_fnms, h, w = load_images(calib_imgs_path)

# Using ArUco to detect markers in the images 
print("Detecting markers in images...")
object_points_list, image_points_list, valid_images = detect_markers_in_images(img_list, detector,board_custom, valid_ids)

# Calculates the camera intrinsic matrix, K.
K = calibrate_and_save(object_points_list, image_points_list, w, h, valid_ids)

# Calculates the camera poses for each image.
camera_poses = []
for i, idx in enumerate(valid_images):
    img = img_list[idx]
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(img_gray)
    if ids is not None:
        # Filter to outer markers
        valid_corners = []
        valid_ids_list = []
        for j, marker_id in enumerate(ids.flatten()):
            if marker_id in valid_ids:
                valid_corners.append(corners[j])
                valid_ids_list.append(marker_id)
        if len(valid_ids_list) > 3:
            valid_corners = tuple(valid_corners)
            valid_ids_list = np.array(valid_ids_list).reshape(-1, 1)
            obj_pts, img_pts = board_custom.matchImagePoints(valid_corners, valid_ids_list)
            if obj_pts is not None and len(obj_pts) > 3:
                success, r_control, t_control = cv2.solvePnP(obj_pts, img_pts, K, None)
                if success:
                    
                    
                    #########################################################################################
                    # Estimate the camera pose for this detected board.
                    R, t = calculate_pose_plane_zhang(np.squeeze(img_pts), np.squeeze(obj_pts), K)
                    #########################################################################################
                    
                    
                    # Sanity check Zhang Method
                    R_control, _ = cv2.Rodrigues(r_control)
                    R_error = ((R-R_control)**2).sum()
                    t_error = ((t-t_control)**2).sum()
                    print(f"Image {idx} ({calib_fnms[idx].name}): Rotation error = {R_error:.6f}, Translation error = {t_error:.6f}, Num points = {len(obj_pts)}")
                    if R_error < 1e-2 and t_error < 2e-1: 
                        print(f"Calibration using Zhang's method is accurate for image {idx} ({calib_fnms[idx].name})")
                    else:
                        print(f"No accurate calibration for image {idx} ({calib_fnms[idx].name})")
                    # Cam2World transforms 
                    R_cam = R.T
                    t_cam = -R_cam @ t
                    camera_poses.append({
                        'R': R_cam,
                        't': t_cam.flatten(),
                        'idx': idx,
                        'filename': calib_fnms[idx].name
                    })
# Save poses for downstream visualization and NeRFStudio conversion.
np.savez('camera_poses_custom.npz',
         camera_poses=camera_poses,
         )
