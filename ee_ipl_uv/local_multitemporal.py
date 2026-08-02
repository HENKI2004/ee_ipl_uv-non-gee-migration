# ee_ipl_uv/local_multitemporal.py

import glob
import os
import re

import numpy as np
import rasterio
from sklearn.cluster import KMeans
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge


class LocalCloudMasking:
    def __init__(self, folder_path, sat_system="landsat"):
        """
        Initializes the local time series from downloaded .tif files and sorts them chronologically.
        """
        self.folder_path = folder_path
        self.sat_system = sat_system

        raw_files = glob.glob(os.path.join(folder_path, "*.tif"))

        # Sortierung anch datum muss vlt angepasst werden je anch format
        def extract_date(filepath):
            match = re.search(r'\d{8}', os.path.basename(filepath))
            return match.group(0) if match else "00000000"
        
        self.tif_files = sorted(raw_files, key=extract_date)
        self.num_images = len(self.tif_files)

        if sat_system == "landsat":
            self.idx_rgb = [3, 2, 1]        # B4 (Red), B3 (Green), B2 (Blue)
            self.idx_features = [4, 5, 6]   
            self.scale_factor = 65535.0        
        else: # sentinel
            self.idx_rgb = [3, 2, 1]        # B4 (Red), B3 (Green), B2 (Blue)
            self.idx_features = [4, 5, 6]   # B8, B11, B12
            self.scale_factor = 3000.0      

    def predict_background(self, image_index, method="linear", max_cloud_cover=0.15):
        """
        Predicts the cloud-free background for a specific image index using
        ONLY filtered, clean historical scenes.
        """
        if image_index < 1:
            raise ValueError("image_index must be at least 1!")

        image_list = []
        for f in self.tif_files[:image_index + 1]:
            with rasterio.open(f) as src:
                image_list.append(src.read())
                
        data_cube = np.array(image_list, dtype=np.float32) / self.scale_factor
        _, num_bands, height, width = data_cube.shape

        valid_historical_indices = []


        # Aussortieren von bilder mit zu hohen wolkenanteil (wolkenanteil muss vlt angepasst werden + richtiges band jenach sateliten version)
        for t in range(image_index): 
            raw_scene = image_list[t]
            official_qa = self.get_official_reference(raw_scene)
            
            valid_mask = raw_scene[0] > 0
            if np.sum(valid_mask) > 0:
                cloud_ratio = np.sum((official_qa == 2) & valid_mask) / np.sum(valid_mask)
            else:
                cloud_ratio = 1.0
            
            if cloud_ratio <= max_cloud_cover:
                valid_historical_indices.append(t)

        if len(valid_historical_indices) == 0:
            cloud_ratios = []
            for t in range(image_index):
                raw_scene = image_list[t]
                official_qa = self.get_official_reference(raw_scene)
                valid_mask = raw_scene[0] > 0
                c_ratio = np.sum((official_qa == 2) & valid_mask) / np.sum(valid_mask) if np.sum(valid_mask) > 0 else 1.0
                cloud_ratios.append((c_ratio, t))
            cloud_ratios.sort(key=lambda x: x[0])
            valid_historical_indices = [x[1] for x in cloud_ratios[:min(2, len(cloud_ratios))]]

        forecast_bands = []
        
        for b_idx in self.idx_rgb:
            band_layer = b_idx - 1 
            
            if method == "persistence":
                last_clean_t = valid_historical_indices[-1]
                pred_band = data_cube[last_clean_t, band_layer, :, :]
                
            elif method == "percentile":
                clean_cube = data_cube[valid_historical_indices, band_layer, :, :]
                pred_band = np.median(clean_cube, axis=0)
                
            elif method in ["linear", "kernel"]:
                X_train_list, Y_train_list = [], []
                
                for t in valid_historical_indices:
                    feat_t = np.array([data_cube[t, f_i - 1] for f_i in self.idx_features]).reshape(len(self.idx_features), -1).T
                    targ_t = data_cube[t, band_layer, :, :].flatten()
                    
                    X_train_list.append(feat_t)
                    Y_train_list.append(targ_t)
                
                X_train = np.vstack(X_train_list)
                Y_train = np.concatenate(Y_train_list)
                
                X_test = np.array([data_cube[image_index, f_i - 1] for f_i in self.idx_features]).reshape(len(self.idx_features), -1).T
                
                valid_train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(Y_train)
                X_train = X_train[valid_train_mask]
                Y_train = Y_train[valid_train_mask]
                X_test = np.nan_to_num(X_test, nan=0.0, posinf=1.0, neginf=0.0)

                if len(X_train) == 0:
                    raise ValueError(f"No valid, finite pixels found for training at image index {image_index}!")
                
                if method == "linear":
                    model = Ridge(alpha=0.1)
                    sample_size = min(10000, len(X_train))
                else: # kernel
                    model = KernelRidge(alpha=0.1, kernel='rbf', gamma=0.01)
                    sample_size = min(1000, len(X_train))
                    
                sample_indices = np.random.choice(len(X_train), size=sample_size, replace=False)
                model.fit(X_train[sample_indices], Y_train[sample_indices])

                pred_flat = model.predict(X_test)
                pred_band = pred_flat.reshape(height, width)
                
            else:
                raise ValueError(f"Unknown method '{method}' specified.")
                
            forecast_bands.append(pred_band)
            
        reconstructed_background = np.dstack(forecast_bands) * self.scale_factor
        return data_cube[image_index] * self.scale_factor, reconstructed_background

    def compute_cloud_mask(self, image_index, method="linear", n_clusters=10):
        real_image_raw, background_raw = self.predict_background(image_index, method=method)
        
        real_image_rgb = np.dstack([real_image_raw[i-1] for i in self.idx_rgb])
        real_image_rgb = np.clip(real_image_rgb / self.scale_factor, 0, 1)
        
        background_rgb = np.clip(background_raw / self.scale_factor, 0, 1)
        
        difference = np.abs(real_image_rgb - background_rgb)
        difference_flat = difference.reshape(-1, 3)
        
        not_black_mask = (real_image_rgb.sum(axis=2) > 0.0).flatten()
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        filtered_labels = kmeans.fit_predict(difference_flat[not_black_mask])
        
        raw_cluster_labels = np.full(difference_flat.shape[0], 99, dtype=np.int32)
        raw_cluster_labels[not_black_mask] = filtered_labels
        raw_cluster_img = raw_cluster_labels.reshape(real_image_rgb.shape[0], real_image_rgb.shape[1])

        real_red = real_image_rgb[:, :, 0]
        bg_red = background_rgb[:, :, 0]
        signed_diff_red = real_red - bg_red
        
        final_cloud_mask = np.zeros_like(raw_cluster_img, dtype=np.uint8)
        
        cloud_threshold = 0.04   
        shadow_threshold = -0.02 
        min_red_reflectance = 0.10
        
        for cluster_id in range(n_clusters):
            cluster_mask = (raw_cluster_img == cluster_id)
            cluster_diff_values = signed_diff_red[cluster_mask]
            cluster_real_red = real_red[cluster_mask]

            if len(cluster_diff_values) > 0:
                mean_cluster_diff = np.mean(cluster_diff_values)
                mean_cluster_real_red = np.mean(cluster_real_red)

            if mean_cluster_diff > cloud_threshold and mean_cluster_real_red > min_red_reflectance:
                final_cloud_mask[cluster_mask] = 2  # CLOUD 
            elif mean_cluster_diff < shadow_threshold:
                final_cloud_mask[cluster_mask] = 1  # SHADOW
            else:
                final_cloud_mask[cluster_mask] = 0  # CLEAR
                    
        return real_image_rgb, final_cloud_mask, background_rgb
    
    def get_official_reference(self, real_image_raw):
        height, width = real_image_raw.shape[1], real_image_raw.shape[2]
        reference_mask = np.zeros((height, width), dtype=np.uint8)
        
        if self.sat_system == "landsat":
            qa_pixel = real_image_raw[6].astype(np.uint16)
            is_cloud = (qa_pixel & (1 << 3)) > 0
            is_shadow = (qa_pixel & (1 << 4)) > 0
            
            reference_mask[is_shadow] = 1
            reference_mask[is_cloud] = 2
        else: # sentinel
            opaque = real_image_raw[6]
            cirrus = real_image_raw[7]
            reference_mask[cirrus == 1] = 1
            reference_mask[opaque == 1] = 2
            
        return reference_mask