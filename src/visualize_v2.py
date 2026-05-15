import argparse
import os
import webbrowser

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import cv2

# 3D marker corner coordinates for the custom ArUco calibration board.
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
        [18.51, 4.77, 0.0],  #22
        [18.51, 8.97, 0.0],  #23
        [14.31, 8.97, 0.0],  #24
        [0.0, 9.54, 0.0],    #25
        [4.2, 9.54, 0.0],    #26
        [4.2, 13.74, 0.0],   #27
        [0.0, 13.74, 0.0],   #28
        [14.31, 9.54, 0.0],  #29
        [18.51, 9.54, 0.0],  #30     
        [18.51, 13.74, 0.0], #31
        [14.31, 13.74, 0.0], #32
        [0.0, 14.31, 0.0],   #33
        [4.2, 14.31, 0.0],   #34
        [4.2, 18.51, 0.0],   #35
        [0.0, 18.51, 0.0],   #36
        [14.31, 14.31, 0.0], #37
        [18.51, 14.31, 0.0], #38
        [18.51, 18.51, 0.0], #39 
        [14.31, 18.51, 0.0], #40
        [0.0, 19.08, 0.0],   #41    
        [4.2, 19.08, 0.0],   #42
        [4.2, 23.28, 0.0],   #43
        [0.0, 23.28, 0.0],   #44   
        [4.77, 19.08, 0.0],  #45
        [8.97, 19.08, 0.0],  #46
        [8.97, 23.28, 0.0],  #47
        [4.77, 23.28, 0.0],  #48
        [9.54, 19.08, 0.0],  #49
        [13.74, 19.08, 0.0], #50
        [13.74, 23.28, 0.0], #51
        [9.54, 23.28, 0.0],  #52
        [14.31, 19.08, 0.0], #53
        [18.51, 19.08, 0.0], #54
        [18.51, 23.28, 0.0], #55
        [14.31, 23.28, 0.0], #56 
    ],
    dtype=np.float32,
)
####################################################################################################
####################################################################################################
def load_camera_poses(dataset_name: str):
    poses_data = np.load(f'camera_poses_{dataset_name}.npz', allow_pickle=True)
    return poses_data['camera_poses'].tolist()

def create_marker_corner_points():
    traces = []
    corner_points_x = obj_points_board[:, 0]
    corner_points_y = obj_points_board[:, 1]
    corner_points_z = obj_points_board[:, 2]
    corner_labels = [f'M{i}' for i in range(len(obj_points_board))]
    
   
    traces.append(go.Scatter3d(
        x=corner_points_x,
        y=corner_points_y,
        z=corner_points_z,
        mode='markers',
        marker=dict(
            size=3,
            color='darkblue',
            symbol='circle',
            line=dict(width=1, color='white')
        ),
        name=f'Marker Corners ({len(corner_points_x)} points)',
        showlegend=True,
        hovertemplate='%{text}<br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>',
        text=corner_labels
    ))
    
    axis_length = 10
    traces.append(go.Scatter3d(
        x=[0, axis_length], y=[0, 0], z=[0, 0],
        mode='lines+text',
        line=dict(color='red', width=4),
        text=['', 'X'],
        textfont=dict(size=12, color='red'),
        name='World X',
        showlegend=True
    ))
    traces.append(go.Scatter3d(
        x=[0, 0], y=[0, axis_length], z=[0, 0],
        mode='lines+text',
        line=dict(color='green', width=4),
        text=['', 'Y'],
        textfont=dict(size=12, color='green'),
        name='World Y',
        showlegend=True
    ))
    traces.append(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[0, axis_length],
        mode='lines+text',
        line=dict(color='blue', width=4),
        text=['', 'Z'],
        textfont=dict(size=12, color='blue'),
        name='World Z',
        showlegend=True
    ))
    
    return traces

def create_camera_frustum(R, t, scale=5.0, color='blue', flip_mode="legacy"):
    if flip_mode == "legacy":
        # I added this flip option here because the ArUco board we were given to print was inverted,
        # and without it the camera poses look mirrored in the visualization. I gave it to option to debug because I was lost with marker positons.
        world_flip = np.diag([1.0, 1.0, -1.0])
        cam_flip = np.diag([1.0, -1.0, 1.0])
        R = world_flip @ R @ cam_flip
        t = world_flip @ np.array(t).reshape(3)
        R = R @ np.diag([-1.0, -1.0, 1.0])
    frustum_points = np.array([
        [0, 0, 0],
        [-1, -0.75, 2],
        [1, -0.75, 2],
        [1, 0.75, 2],
        [-1, 0.75, 2]
    ]) * scale
    
    # Transform each point from camera frame to world frame
    # R is camera-to-world rotation, t is camera position in world
    t = np.array(t).flatten()
    frustum_world = np.array([R @ p + t for p in frustum_points])
    
    traces = []
    edges = [[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]]
    edge_x, edge_y, edge_z = [], [], []
    for edge in edges:
        for idx in edge:
            edge_x.append(frustum_world[idx, 0])
            edge_y.append(frustum_world[idx, 1])
            edge_z.append(frustum_world[idx, 2])
        edge_x.append(None)
        edge_y.append(None)
        edge_z.append(None)
    
    traces.append(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color=color, width=2),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    traces.append(go.Scatter3d(
        x=[t[0]], y=[t[1]], z=[t[2]],
        mode='markers',
        marker=dict(size=4, color=color),
        showlegend=False,
        hovertemplate=f'Camera<br>X: {t[0]:.1f}<br>Y: {t[1]:.1f}<br>Z: {t[2]:.1f}<extra></extra>'
    ))
    
    axis_len = scale * 0.8
    for axis, color_axis in [([axis_len,0,0], 'red'), ([0,axis_len,0], 'green'), ([0,0,axis_len], 'blue')]:
        axis_world = R @ np.array(axis)
        traces.append(go.Scatter3d(
            x=[t[0], t[0] + axis_world[0]],
            y=[t[1], t[1] + axis_world[1]],
            z=[t[2], t[2] + axis_world[2]],
            mode='lines',
            line=dict(color=color_axis, width=3),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    return traces

def generate_static_views(fig, views_dir: str, camera_poses):
    if not os.path.exists(views_dir):
        os.makedirs(views_dir)
    views = {
        "top_view": {
            "eye": dict(x=0, y=0, z=2),
            "up": dict(x=0, y=1, z=0),
            "center": dict(x=0, y=0, z=0),
            "title": "Top View (Z-direction)"
        },
        "side_view_x": {
            "eye": dict(x=2, y=0, z=0),
            "up": dict(x=0, y=0, z=1),
            "center": dict(x=0, y=0, z=0),
            "title": "Side View (X-direction)"
        }
    }
    
    for view_name, view_config in views.items():
        fig.update_layout(
            title=dict(
                text=f'<b>{view_config["title"]}</b><br>' +
                      f'<sub>{len(camera_poses)} Camera Poses</sub>',
                x=0.5,
                xanchor='center',
                font=dict(size=18)
            ),
            scene=dict(
                xaxis=dict(title='X (cm)', range=[-40, 60]),
                yaxis=dict(title='Y (cm)', range=[-40, 60]),
                zaxis=dict(title='Z (cm)', range=[-60, 30], autorange='reversed'),
                aspectmode='data',
                camera=dict(
                    eye=view_config["eye"],
                    up=view_config["up"],
                    center=view_config["center"]
                )
            ),
            width=1400,
            height=900,
            showlegend=True,
            legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)')
        )
        
        output_file = os.path.join(views_dir, f"{view_name}.png")
        pio.write_image(fig, output_file, format="png", width=1400, height=900)

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize camera poses.")
    parser.add_argument("--dataset", default="dataset_1", help="Dataset name (matches camera_poses_<dataset>.npz).")
    parser.add_argument("--views-dir", default="static_views", help="Folder to write static view PNGs.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the HTML visualization.")
    parser.add_argument(
        "--flip-mode",
        choices=["none", "legacy"],
        default="legacy",
        # I made legacy the default so I don't forget the flip when I visualize poses.
        help="Apply legacy axis flips used in earlier visualization tweaks.",
    )
    parser.add_argument(
        "--plot-samples",
        action="store_true",
        help="Plot 3 sample images from each dataset.",
    )
    args = parser.parse_args()

    if args.plot_samples:
        def pick_images(folder, count):
            exts = (".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG")
            files = sorted([f for f in os.listdir(folder) if f.endswith(exts)])
            return [os.path.join(folder, f) for f in files[:count]]

        img_paths_1 = pick_images(os.path.join("dataset_1", "images"), 3)
        img_paths_2 = pick_images(os.path.join("dataset_2", "images"), 3)
        img_paths = img_paths_1 + img_paths_2

        fig = make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[os.path.basename(p) for p in img_paths],
        )
        for idx, path in enumerate(img_paths):
            row = 1 if idx < 3 else 2
            col = (idx % 3) + 1
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            fig.add_trace(go.Image(z=img), row=row, col=col)
        fig.update_layout(height=800, width=1200, margin=dict(l=10, r=10, t=60, b=10))
        fig.show()

    camera_poses = load_camera_poses(args.dataset)

    fig = go.Figure()

    for trace in create_marker_corner_points():
        fig.add_trace(trace)

    sample_step = max(1, len(camera_poses) // 15)
    color = 'blue'  # Same color for all frustums

    for pose in camera_poses[::sample_step]:
        for trace in create_camera_frustum(
            pose['R'],
            pose['t'],
            scale=2.5,
            color=color,
            flip_mode=args.flip_mode,
        ):
            fig.add_trace(trace)

    fig.update_layout(
        title=dict(
            text=f'<b>3D Visualization poses</b><br><br>' +
                 f'<sub> {len(camera_poses)} Camera Poses</sub>',
            x=0.5,
            xanchor='center',
            font=dict(size=18)
        ),
        scene=dict(
            xaxis=dict(title='X (cm)', range=[-40, 60]),
            yaxis=dict(title='Y (cm)', range=[-40, 60]),
            zaxis=dict(title='Z (cm)', range=[-60, 30], autorange='reversed'),
            aspectmode='data',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        width=1400,
        height=900,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)')
    )

    html_path = f'camera_poses_{args.dataset}_3d.html'
    fig.write_html(html_path)
    generate_static_views(fig, args.views_dir, camera_poses)
    if not args.no_open:
        webbrowser.open(html_path)


if __name__ == "__main__":
    main()
