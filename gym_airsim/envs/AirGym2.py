import cv2
import logging
import sys
import numpy as np
import gym
from gym import spaces
from gym.utils import seeding
from gym.spaces import Box, Tuple

from gym_airsim.envs.myAirSimClient2 import myAirSimClient

logger = logging.getLogger(__name__)

class AirSimEnv(gym.Env):
    
    metadata = {"render.modes": []}

    def __init__(self):
        super().__init__()
        
        # --- Drone state ---
        self.goal = [130.877, -20.265]

        self.simage = np.zeros((20, 100), dtype=np.uint8)  # Depth camera
        self.svelocity = np.zeros((3,), dtype=np.float32)
        self.sdistance = np.zeros((3,), dtype=np.float32)
        self.sgeofence = np.zeros((6,), dtype=np.float32)
        self.stotalvelocity = np.zeros((12,), dtype=np.float32)
        self.stotaldistance = np.zeros((12,), dtype=np.float32)
        self.stotalgeofence = np.zeros((24,), dtype=np.float32)

        # --- Action & observation spaces ---
        self.action_space = spaces.Discrete(6)
        self.slidar = np.zeros((360,), dtype=np.float32)

        self.observation_space = Tuple((
            # Box(low=-np.inf, high=np.inf, shape=(20, 100), dtype=np.uint8),  # Depth image
            Box(low=0, high=255, shape=(20, 100), dtype=np.uint8),     
            Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32),   # goal (x, y)
            Box(low=-np.inf, high=np.inf, shape=(360,), dtype=np.float32),    # LiDAR
            Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32),     # velocity history
            Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32),     # distance history
            Box(low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32),     # geofence history
        ))

        self.episodeN = 0
        self.stepN = 0        
        self.allLogs = {}

        self.seed()
        self.airgym = myAirSimClient()
        
    def _compute_distance(self, now):
        x = float(now.get('x_val', 0.0))
        y = float(now.get('y_val', 0.0))        
        return float(np.sqrt((self.goal[0] - x) ** 2 + (self.goal[1] - y) ** 2))
    # def state(self, prevVel, prevDst, prevGeo):
    #     totalVel = np.concatenate([self.svelocity, prevVel]).astype(np.float32)   
    #     totalDst = np.concatenate([self.sdistance, prevDst]).astype(np.float32)   
    #     totalGeo = np.concatenate([self.sgeofence, prevGeo]).astype(np.float32)   
    #     return self.simage, self.slidar, totalVel, totalDst, totalGeo
    def state(self, prevVel, prevDst, prevGeo):
        totalVel = np.concatenate([self.svelocity, prevVel]).astype(np.float32)
        totalDst = np.concatenate([self.sdistance, prevDst]).astype(np.float32)
        totalGeo = np.concatenate([self.sgeofence, prevGeo]).astype(np.float32)
        
        goal_array = np.array(self.goal, dtype=np.float32)  # <--- tambahkan goal
        
        return self.simage, self.slidar, totalVel, totalDst, totalGeo, goal_array

    def computeReward(self, now):
        distance_now = self._compute_distance(now)
        distance_before = float(self.allLogs['distance'][-1])
        moved_toward_goal = distance_before - distance_now

        reward = -1.0
        reward += 5.0 * moved_toward_goal
        reward += 50.0 * np.exp(-distance_now / 10.0)  # bonus mendekati goal

        return float(reward), float(distance_now)
    
    def step(self, action=None):
        safe_distance = 1.0  # jarak aman sensor
     
        now = self._safe_get_position()        
        col_info = self.airgym.simGetCollisionInfo()
        collided = col_info.has_collided

        # default
        distance = self._compute_distance(now)
        reward = 0.0

        ignore_list = ["Floor", "Landscape", "Road"]

        
        if collided:
            if any(name in col_info.object_name for name in ignore_list):

                collided = False  
                
            else:
                print(f"[COLLISION] with {col_info.object_name}")                
                reward = -100.0    
                done = True
                self.airgym.hoverAsync().join()
                self.airgym.AirSim_reset()                
                distance = self._compute_distance(now)
        else:
            reward, distance = self.computeReward(now)
            

        # --- Ambil sensor ---        

        self.slidar = self._safe_get_lidar()
        self.simage = self._safe_get_depth()        
        
        # --- Safety check pakai Depth ---
        min_depth = self.min_depth_distance(self.simage)
        if min_depth < 0.3:   # threshold 30 cm, bisa disesuaikan
            print(f"[DEPTH CRASH] Drone terlalu dekat dengan obstacle ({min_depth:.2f} m) → reset")
            reward = -100.0            
            done = True            
            obs = self.reset()
            return obs, float(reward), bool(done), {"x_pos": now.get('x_val', 0.0), "y_pos": now.get('y_val', 0.0)}

        if min_depth < safe_distance:
            reward -= 10.0
            action_safe = self.choose_safe_action_from_depth(self.simage, safe_distance)
            print(f"[DEPTH SAFETY] Too close ({min_depth:.2f} m). Forcing action -> {action_safe}")
            action = action_safe
            self.airgym.take_action(action)
            

        # --- Safety check pakai LiDAR ---
        min_dist = float(np.min(self.slidar)) if self.slidar.size > 0 else np.inf
        if min_dist < safe_distance:
            reward -= 10.0
            action_safe = self.choose_safe_action_from_lidar(safe_distance)
            print(f"[LIDAR SAFETY] Too close ({min_dist:.2f} m). Forcing action -> {action_safe}")
            action = action_safe
               
            self.airgym.take_action(action)

        # --- Override ketinggian ---
        try:
            z = self.airgym.getMultirotorState().kinematics_estimated.position.z_val
        except:
            z = self.airgym.z  # fallback
        # min-2
        # max -20
        min_alt = self.airgym.minz   # batas bawah
        max_alt = self.airgym.maxz   # batas atas

        
        if z > min_alt:  # terlalu rendah → naik
            print(f"[HEIGHT OVERRIDE] z={z:.2f} < min_alt {min_alt}, forcing UP")
            action = 4
            self.airgym.take_action(action)
        elif z < max_alt:  # terlalu tinggi → turun
            print(f"[HEIGHT OVERRIDE] z={z:.2f} > max_alt {max_alt}, forcing DOWN")
            action = 5
            self.airgym.take_action(action)

        if z < max_alt or z > min_alt:
                    reward -= 10.0
                    
        self.airgym.take_action(action)
        # --- Goal check ---
        if distance < 3.0:
            done = True
            reward = 100.0
            try:
                self.airgym.land_drone()
                with open("reached.txt", "a") as f:
                    f.write(str(self.episodeN) + ", ")
            except:
                pass
        else:
            done = False
        
        # --- Update log & state ---
        self.addToLog('reward', float(reward))
        self.addToLog('distance', float(distance))
        self.addToLog('action', int(action))        
        self.svelocity = self._safe_map_velocity()
        self.sdistance = self._safe_map_distance(self.goal)
        self.sgeofence = self._safe_map_geofence()
        self.addToLog('svelocity', self.svelocity.copy())
        self.addToLog('sdistance', self.sdistance.copy())
        self.addToLog('sgeofence', self.sgeofence.copy())
        
        rewardSum = float(np.sum(self.allLogs['reward']))
        if rewardSum < -300.0:
            done = True
        
        # --- Print progress ---
        sys.stdout.write(
            f"\r\x1b[K{self.episodeN}/{self.stepN} ==> reward/accum: {reward:.1f}/{rewardSum:.1f}\t act {action:>2}  minLidar: {min_dist:.2f}"
        )
        sys.stdout.flush()
        
        preVel, preDst, preGeo = self.gatherPreviousValues()
        obs = self.state(preVel, preDst, preGeo)
        
        self.stepN += 1
        return obs, float(reward), bool(done), {"x_pos": now.get('x_val', 0.0), "y_pos": now.get('y_val', 0.0)}
    # ---------------- DEPTH & LIDAR SAFETY ----------------
    def _safe_get_lidar(self):
        try:
            data = self.airgym.get_lidar_distances()
            flat = []
            for p in data:
                if isinstance(p, (list, tuple, np.ndarray)):
                    flat.extend(p)
                else:
                    flat.append(p)
            arr = np.array(flat, dtype=np.float32)
            arr_fixed = np.zeros((360,), dtype=np.float32)
            arr_fixed[:min(arr.size, 360)] = arr[:min(arr.size, 360)]
            return arr_fixed
        except Exception as e:
            logger.error(f"getLidarData error: {e}")
            return np.zeros((360,), dtype=np.float32)
    def choose_safe_action_from_lidar(self, safe_distance=1.0):
        
        if self.slidar is None or self.slidar.size == 0:
            return 3  # fallback: mundur
        sector_size = 90
        sector_dist = []
        for i in range(0, 360, sector_size):
            sector = self.slidar[i:i+sector_size]
            mean_dist = np.mean(sector) if sector.size > 0 else 0
            sector_dist.append(mean_dist)
        # mapping sederhana: depan=0°, kiri=90°, belakang=180°, kanan=270°
        mapping = {0:0, 1:1, 2:3, 3:2}  
        # (opsional) bisa tambahkan aturan naik/turun kalau ada 3D lidar
        best_sector = int(np.argmax(sector_dist))
        best_action = mapping.get(best_sector, 3)
        if sector_dist[best_sector] < safe_distance:
            # semua sempit → mundur
            return 3
        return best_action
    def _safe_get_depth(self):
        
        try:
            depth = self.airgym.getScreenDepthVis()
            if depth.shape != (20, 100):
                depth_resized = cv2.resize(depth, (100, 20))
                return depth_resized.astype(np.uint8)
            return depth.astype(np.uint8)
        except Exception as e:
            logger.error(f"getDepth error: {e}")
            return np.zeros((20, 100), dtype=np.uint8)
    def min_depth_distance(self, depth_image, use_band=True):
        max_range = 20.0
        depth_meters = (depth_image.astype(np.float32) / 255.0) * max_range

        if use_band:
            # ambil 4 baris tengah untuk lebih stabil
            mid_band = depth_meters[8:12, :]
            val = float(np.median(mid_band))
        else:
            mid_row = depth_meters[depth_image.shape[0] // 2, :]
            val = float(np.median(mid_row))

        return val

    def choose_safe_action_from_depth(self, depth_image, safe_distance=1.0):
        
        if depth_image is None or depth_image.size == 0:
            return 3  # fallback mundur
        
        max_range = 20.0
        # max_range = 150.0
        depth_meters = (depth_image.astype(np.float32) / 255.0) * max_range
        # Bagi ke region: kiri, tengah, kanan (horizontal)
        left_region = depth_meters[:, :33]
        mid_region  = depth_meters[:, 33:67]
        right_region= depth_meters[:, 67:]
        # Bagi ke region vertikal (atas & bawah dari mid)
        top_region    = depth_meters[:10, :]
        bottom_region = depth_meters[10:, :]
        mean_left  = np.mean(left_region)
        mean_mid   = np.mean(mid_region)
        mean_right = np.mean(right_region)
        mean_top   = np.mean(top_region)
        mean_bottom= np.mean(bottom_region)
        # Cari arah dengan ruang terluas
        options = {
            0: mean_mid,    # forward
            1: mean_left,   # left
            2: mean_right,  # right
            4: mean_top,    # up
            5: mean_bottom  # down
        }
        best_action = max(options, key=options.get)
        best_value = options[best_action]
        if best_value < safe_distance:
            # Semua sempit → mundur
            return 3
        return best_action

    # ---------------- RESET ----------------
    def reset(self):        
        try:
            self.airgym.AirSim_reset()
        except Exception as e:
            logger.warning(f"AirSim_reset failed (continuing): {e}")    

        # self.goal = np.array([10.877, -10.265], dtype=np.float32)

        self.slidar = self._safe_get_lidar()
        self.simage = self._safe_get_depth()
        self.episodeN += 1
        self.stepN = 0
    
        distance0 = float(np.sqrt(self.goal[0] ** 2 + self.goal[1] ** 2))
        self.allLogs = {'reward': [0.0], 'distance': [distance0], 'action': [1]}    
        self.svelocity = self._safe_map_velocity()
        self.sdistance = self._safe_map_distance(self.goal)
        self.sgeofence = self._safe_map_geofence()
    
        self.allLogs['svelocity'] = [self.svelocity.copy()] * 3
        self.allLogs['sdistance'] = [self.sdistance.copy()] * 3
        self.allLogs['sgeofence'] = [self.sgeofence.copy()] * 3
        preVel, preDst, preGeo = self.gatherPreviousValues()
        obs = self.state(preVel, preDst, preGeo)
        return obs
    

    # ---------------- STATE & LOG ----------------

    def addToLog(self, key, value):
        if key not in self.allLogs:
            self.allLogs[key] = []
        self.allLogs[key].append(value)

    def gatherPreviousValues(self):
        vel_last = self.allLogs['svelocity'][-1]
        vel_twolast = self.allLogs['svelocity'][-2]
        vel_threelast = self.allLogs['svelocity'][-3]
        dst_last = self.allLogs['sdistance'][-1]
        dst_twolast = self.allLogs['sdistance'][-2]
        dst_threelast = self.allLogs['sdistance'][-3]
        geo_last = self.allLogs['sgeofence'][-1]
        geo_twolast = self.allLogs['sgeofence'][-2]
        geo_threelast = self.allLogs['sgeofence'][-3]

        preVel = np.concatenate([vel_last, vel_twolast, vel_threelast]).astype(np.float32)
        prevDst = np.concatenate([dst_last, dst_twolast, dst_threelast]).astype(np.float32)
        prevGeo = np.concatenate([geo_last, geo_twolast, geo_threelast]).astype(np.float32)
        return preVel, prevDst, prevGeo

    def _safe_get_position(self):
        try:
            pos = self.airgym.getMultirotorState().kinematics_estimated.position
            return {'x_val': float(pos.x_val), 'y_val': float(pos.y_val)}
        except Exception as e:
            logger.error(f"getPosition error: {e}")
            return {'x_val': 0.0, 'y_val': 0.0}

    def _safe_map_velocity(self):
        try:
            v = np.asarray(self.airgym.mapVelocity(), dtype=np.float32).reshape(-1)
            return v if v.shape == (3,) else np.zeros((3,), dtype=np.float32)
        except Exception as e:
            logger.error(f"mapVelocity error: {e}")
            return np.zeros((3,), dtype=np.float32)

    def _safe_map_distance(self, goal):
        try:
            d = np.asarray(self.airgym.mapDistance(goal), dtype=np.float32).reshape(-1)
            return d if d.shape == (3,) else np.zeros((3,), dtype=np.float32)
        except Exception as e:
            logger.error(f"mapDistance error: {e}")
            return np.zeros((3,), dtype=np.float32)

    def _safe_map_geofence(self):
        try:
            g = np.asarray(self.airgym.mapGeofence(), dtype=np.float32).reshape(-1)
            return g if g.shape == (6,) else np.zeros((6,), dtype=np.float32)
        except Exception as e:
            logger.error(f"mapGeofence error: {e}")
            return np.zeros((6,), dtype=np.float32)
