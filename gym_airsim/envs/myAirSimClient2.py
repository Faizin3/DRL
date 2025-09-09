import numpy as np
import time
import math
import cv2
from PIL import Image
import airsim

class myAirSimClient(airsim.MultirotorClient):
    def __init__(self, lidar_name="LidarSensor2"):
        super().__init__()
        self.confirmConnection()
        self.enableApiControl(True)
        self.armDisarm(True)

        self.home_pos = self.getMultirotorState().kinematics_estimated.position
        self.home_ori = self.getMultirotorState().kinematics_estimated.orientation

        # Geofence
        self.minx = -100
        self.maxx = 150
        self.miny = -70
        self.maxy = 100
        self.minz = -2
        self.maxz = -20
        self.z = -4
        self.lidar_name = lidar_name

    def movement(self, speed_x, speed_y, speed_z, duration):
        vel = self.getMultirotorState().kinematics_estimated.linear_velocity
        drivetrain = airsim.DrivetrainType.ForwardOnly
        yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=0)

        self.moveByVelocityAsync(
            vx=vel.x_val + speed_x,
            vy=vel.y_val + speed_y,
            vz=vel.z_val + speed_z,
            duration=duration,
            drivetrain=drivetrain,
            yaw_mode=yaw_mode
        ).join()

    # --- Depth Camera Function ---
    # def getScreenDepthVis(self):
    #     try:
    #         responses = self.simGetImages([
    #             airsim.ImageRequest(0, airsim.ImageType.DepthPlanar, True, False)
    #         ])
    #         img1d = np.array(responses[0].image_data_float, dtype=np.float32)
    #         img1d = 255 / np.maximum(np.ones(img1d.size), img1d)
    #         img2d = np.reshape(img1d, (responses[0].height, responses[0].width))

    #         image = np.invert(np.array(Image.fromarray(img2d.astype(np.uint8), mode='L')))

    #         factor = 10
    #         maxIntensity = 255.0
    #         newImage = (maxIntensity) * (image / maxIntensity) ** factor
    #         newImage = newImage.astype(np.uint8)

    #         small = cv2.resize(newImage, (0, 0), fx=0.39, fy=0.38)
    #         cut = small[20:40, :]
    #         return cut
    #     except Exception as e:
    #         print(f"Depth camera error: {e}")
    #         return np.zeros((20, 100), dtype=np.uint8)
    def getScreenDepthVis(self, camera_id=0, use_perspective=True, max_range=100.0, out_size=(100, 20)):
        try:
            img_type = airsim.ImageType.DepthPerspective if use_perspective else airsim.ImageType.DepthPlanar
            resp = self.simGetImages([airsim.ImageRequest(camera_id, img_type, True, False)])[0]
            H, W = resp.height, resp.width
            depth = np.array(resp.image_data_float, dtype=np.float32).reshape(H, W)

            # Bersihkan nilai bermasalah
            depth = np.nan_to_num(depth, nan=max_range, posinf=max_range, neginf=0.0)
            depth[depth < 0.0] = 0.0
            np.clip(depth, 0.0, max_range, out=depth)

            # Resize agar sesuai kebutuhan (20x100)
            if (depth.shape[1], depth.shape[0]) != out_size:
                depth = cv2.resize(depth, out_size, interpolation=cv2.INTER_AREA)

            return depth.astype(np.float32)  # langsung dalam meter
        except Exception as e:
            print(f"Depth (meters) error: {e}")
            return np.zeros(out_size[::-1], dtype=np.float32)

    # def get_depth(self, camera_id=0, use_perspective=True, max_range=100.0, out_size=(100, 20)):     
    #     try:
    #         img_type = airsim.ImageType.DepthPerspective if use_perspective else airsim.ImageType.DepthPlanar
    #         resp = self.simGetImages([airsim.ImageRequest(camera_id, img_type, True, False)])[0]
    #         H, W = resp.height, resp.width
    #         depth = np.array(resp.image_data_float, dtype=np.float32).reshape(H, W)

    #         # Bersihkan nilai bermasalah
    #         depth = np.nan_to_num(depth, nan=max_range, posinf=max_range, neginf=0.0)
    #         depth[depth < 0.0] = 0.0
    #         np.clip(depth, 0.0, max_range, out=depth)

    #         # Resize agar HxW = 20x100 (sesuai obs)
    #         if (depth.shape[1], depth.shape[0]) != out_size:
    #             depth = cv2.resize(depth, out_size, interpolation=cv2.INTER_AREA)

    #         return depth.astype(np.float32)

    #     except Exception as e:
    #         print(f"Depth (meters) error: {e}")
    #         return np.zeros(out_size[::-1], dtype=np.float32)

    def take_action(self, action):
        start = time.time()
        duration = 1
        # duration = 0.5
        outside = self.geofence(self.minx, self.maxx, self.miny, self.maxy, self.minz, self.maxz)

        if action == 0:
            self.movement(1.0, 0, 0, duration)
        elif action == 1:
            self.movement(-1.0, 0, 0, duration)
        elif action == 2:
            self.movement(0, 1.0, 0, duration)
        elif action == 3:
            self.movement(0, -1.0, 0, duration)
        elif action == 4:
            self.movement(0, 0, -1.0, duration)
        elif action == 5:
            self.movement(0, 0, 1.0, duration)
        
        return False

    def geofence(self, minx, maxx, miny, maxy, minz, maxz):
        pos = self.getMultirotorState().kinematics_estimated.position
        if pos.x_val < minx or pos.x_val > maxx:
            return True
        if pos.y_val < miny or pos.y_val > maxy:
            return True
        if pos.z_val > minz or pos.z_val < maxz:
            return True
        return False

    def arrived(self):
        landed = self.moveToZAsync(0, 1).join()
        pos = self.getMultirotorState().kinematics_estimated.position
        if pos.z_val > -1:
            return True
        return landed

    def goal_direction(self, goal, pos):
        yaw = airsim.to_eularian_angles(self.getMultirotorState().kinematics_estimated.orientation)[2]
        yaw_deg = math.degrees(yaw)

        pos_angle = math.atan2(goal[1] - pos.y_val, goal[0] - pos.x_val)
        pos_angle = math.degrees(pos_angle) % 360

        track = math.radians(pos_angle - yaw_deg)
        return ((math.degrees(track) - 180) % 360) - 180

    def mapVelocity(self):
        vel = self.getMultirotorState().kinematics_estimated.linear_velocity
        return np.array([vel.x_val, vel.y_val, vel.z_val])

    def mapGeofence(self):
        pos = self.getMultirotorState().kinematics_estimated.position
        geox1 = self.maxx - pos.x_val
        geox2 = self.minx - pos.x_val
        geoy1 = self.maxy - pos.y_val
        geoy2 = self.miny - pos.y_val
        geoz1 = self.maxz - pos.z_val
        geoz2 = self.minz - pos.z_val
        return np.array([geox1, geox2, geoy1, geoy2, geoz1, geoz2])

    def mapDistance(self, goal):
        pos = self.getMultirotorState().kinematics_estimated.position
        goalx, goaly = goal[0], goal[1]
        xdistance = goalx - pos.x_val
        ydistance = goaly - pos.y_val
        meandistance = np.sqrt((goalx - pos.x_val) ** 2 + (goaly - pos.y_val) ** 2)
        return np.array([xdistance, ydistance, meandistance])

    def get_lidar_data_raw(self, lidar_name=None):
        name = self.lidar_name if lidar_name is None else lidar_name
        try:
            ld = self.getLidarData(lidar_name=name)
        except Exception as e:
            return None
        return ld

    def get_lidar_points(self, lidar_name=None, as_numpy=True):
        ld = self.get_lidar_data_raw(lidar_name)
        if (ld is None) or (not ld.point_cloud):
            return np.zeros((0, 3), dtype=np.float32)

        pts = np.array(ld.point_cloud, dtype=np.float32).reshape(-1, 3)
        if as_numpy:
            return pts
        return pts.tolist()
        
    def get_lidar_distances(self, lidar_name=None):
        pts = self.get_lidar_points(lidar_name)
        if pts.shape[0] == 0:
            # kalau tidak ada data, anggap aman (misal 999m)
            return np.ones((360,), dtype=np.float32) * 999.0

        dists = np.linalg.norm(pts, axis=1)
        return np.nan_to_num(dists, nan=999.0, posinf=999.0, neginf=999.0)

    def AirSim_reset(self):
        self.reset()
        time.sleep(0.2)
        self.enableApiControl(True)
        self.armDisarm(True)
        time.sleep(1)
        self.moveToZAsync(self.z, 3).join()
        time.sleep(3)
