import numpy as np
import cv2

class IMUData:
    def __init__(self, timestamp, gyro, acc):
        self.timestamp = timestamp
        self.gyro = gyro
        self.acc = acc

class IMUPreintegrator:
    def __init__(self, initial_acc_bias, initial_gyro_bias):
        self.delta_p = np.zeros((3, 1))
        self.delta_v = np.zeros((3, 1))
        self.delta_R = np.eye(3)

        self.acc_bias = initial_acc_bias
        self.gyro_bias = initial_gyro_bias

        self.last_timestamp = None

    def integrate_measurement(self, imu_data):
        if self.last_timestamp is None:
            self.last_timestamp = imu_data.timestamp
            return

        dt = (imu_data.timestamp - self.last_timestamp) / 1e9 # to seconds
        if dt <= 0:
            return

        corrected_gyro = imu_data.gyro - self.gyro_bias
        corrected_acc = imu_data.acc - self.acc_bias

        R_update, _ = cv2.Rodrigues(corrected_gyro * dt)

        self.delta_p += self.delta_v * dt + 0.5 * self.delta_R @ corrected_acc * (dt**2)
        self.delta_v += self.delta_R @ corrected_acc * dt
        self.delta_R = self.delta_R @ R_update

        self.last_timestamp = imu_data.timestamp

    def reset(self):
        self.delta_p.fill(0)
        self.delta_v.fill(0)
        self.delta_R = np.eye(3)
        self.last_timestamp = None
