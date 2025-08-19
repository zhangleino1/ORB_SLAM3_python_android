import argparse
import os
import cv2
import numpy as np
from python.system import System
from python.imu import IMUData
import matplotlib.pyplot as plt

def load_euroc_dataset(dataset_path):
    cam0_data_path = os.path.join(dataset_path, "mav0", "cam0", "data")
    cam0_csv_path = os.path.join(dataset_path, "mav0", "cam0", "data.csv")
    imu0_csv_path = os.path.join(dataset_path, "mav0", "imu0", "data.csv")

    # Load image data
    image_data = []
    with open(cam0_csv_path, 'r') as f:
        try:
            next(f) # skip header
        except StopIteration:
            return []
        for line in f:
            parts = line.strip().split(',')
            image_data.append({
                "timestamp": int(parts[0]),
                "path": os.path.join(cam0_data_path, parts[1])
            })

    # Load IMU data
    imu_data = []
    with open(imu0_csv_path, 'r') as f:
        try:
            next(f) # skip header
        except StopIteration:
            return []
        for line in f:
            parts = line.strip().split(',')
            imu_data.append(IMUData(
                timestamp=int(parts[0]),
                gyro=np.array([float(p) for p in parts[1:4]]).reshape(3, 1),
                acc=np.array([float(p) for p in parts[4:7]]).reshape(3, 1)
            ))

    # Synchronize data
    synced_data = []
    imu_idx = 0
    for i in range(len(image_data)):
        t_img = image_data[i]['timestamp']

        # Find IMU measurements that are between the last image and this one
        if i == 0:
            t_start = 0
        else:
            t_start = image_data[i-1]['timestamp']

        imu_measurements_between_frames = []
        while imu_idx < len(imu_data) and imu_data[imu_idx].timestamp <= t_img:
            if imu_data[imu_idx].timestamp >= t_start:
                imu_measurements_between_frames.append(imu_data[imu_idx])
            imu_idx += 1

        synced_data.append({
            "timestamp": t_img,
            "image_path": image_data[i]['path'],
            "imu": imu_measurements_between_frames
        })

    return synced_data

def main():
    parser = argparse.ArgumentParser(description="Python SLAM Implementation")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the EuRoC dataset directory (e.g., /path/to/MH_01_easy)")
    parser.add_argument("--settings_path", type=str, required=True, help="Path to the settings YAML file")
    parser.add_argument("--sensor", type=str, choices=["monocular", "monocular-inertial"], default="monocular-inertial", help="Sensor type")
    args = parser.parse_args()

    # Create SLAM system
    slam = System(None, args.settings_path, args.sensor)
    print("SLAM system created.")

    # Load dataset
    print("Loading dataset...")
    dataset = load_euroc_dataset(args.dataset_path)
    if not dataset:
        print("Error: Failed to load dataset. Check paths.")
        return
    print(f"Loaded {len(dataset)} images.")

    estimated_poses = []

    # Main loop
    for i, data in enumerate(dataset):
        print(f"Processing frame {i+1}/{len(dataset)}...")

        image = cv2.imread(data['image_path'], cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Warning: Could not read image at {data['image_path']}")
            continue

        timestamp = data['timestamp'] / 1e9 # convert to seconds

        if args.sensor == "monocular-inertial":
            slam.track_monocular_inertial(image, timestamp, data['imu'])
        else:
            slam.track_monocular(image, timestamp)

        # Store the estimated pose
        # Note: The pose is in the frame object, which is inside the tracker
        # This is a simplification. A better way would be to have a callback or a separate thread for this.
        if slam.tracker.last_frame:
            estimated_poses.append(slam.tracker.last_frame.pose)

    # Visualization
    print("Plotting trajectory...")
    poses_array = np.array([pose[:3, 3] for pose in estimated_poses])

    plt.figure()
    plt.plot(poses_array[:, 0], poses_array[:, 2], label="Estimated Trajectory")
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")
    plt.title("Top-down Trajectory View")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

if __name__ == "__main__":
    main()
