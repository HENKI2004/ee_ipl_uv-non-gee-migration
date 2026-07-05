# ee_ipl_uv/local_multitemporal.py

import glob
import os

import numpy as np
import rasterio
from sklearn.cluster import KMeans
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge


class LocalCloudMasking:
    def __init__(self, folder_path, sat_system="landsat"):
        """
        Initializes the local time series from downloaded .tif files.
        """
        self.folder_path = folder_path
        self.sat_system = sat_system
        self.tif_files = sorted(glob.glob(os.path.join(folder_path, "*.tif")))
        self.num_images = len(self.tif_files)
        
        # Define band configurations based on the satellite system
        if sat_system == "landsat":
            self.idx_rgb = [3, 2, 1]        # B4 (Red), B3 (Green), B2 (Blue) -
            self.idx_features = [4, 5, 6]   # Infrared bands for ML modeling (B5, B6, B7)
            self.scale_factor = 65535.0        
        else: # sentinel
            self.idx_rgb = [3, 2, 1]        # B4 (Red), B3 (Green), B2 (Blue)
            self.idx_features = [4, 5, 6]   # B8, B11, B12
            self.scale_factor = 3000.0      

    def predict_background(self, image_index, method="linear"):
        """
        Predicts the cloud-free background for a specific image index.
        """
        if image_index < 2:
            raise ValueError("For multitemporal predictions, the image_index must be at least 2!")

        image_list = []
        for f in self.tif_files[:image_index + 1]:
            with rasterio.open(f) as src:
                image_list.append(src.read())
        
        data_cube = np.array(image_list)
        _, _, height, width = data_cube.shape
        
        forecast_bands = []
        for b_idx in self.idx_rgb:
            band_layer = b_idx - 1 
            
            if method == "persistence":
                pred_band = data_cube[image_index - 1, band_layer, :, :]
                
            elif method == "percentile":
                pred_band = np.median(data_cube[0:image_index, band_layer, :, :], axis=0)
                
            elif method in ["linear", "kernel"]:
                X_train_list, Y_train_list = [], []
                for t in range(1, image_index):
                    feat_t = np.array([data_cube[t-1, f_i-1] for f_i in self.idx_features]).reshape(len(self.idx_features), -1).T
                    targ_t = data_cube[t, band_layer, :, :].flatten()
                    X_train_list.append(feat_t)
                    Y_train_list.append(targ_t)
                
                X_train = np.vstack(X_train_list)
                Y_train = np.concatenate(Y_train_list)
                X_test = np.array([data_cube[image_index-1, f_i-1] for f_i in self.idx_features]).reshape(len(self.idx_features), -1).T
                
                valid_train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(Y_train)
                X_train = X_train[valid_train_mask]
                Y_train = Y_train[valid_train_mask]
                
                X_test = np.nan_to_num(X_test, nan=0.0, posinf=1.0, neginf=0.0)

                if len(X_train) == 0:
                    raise ValueError(f"No valid, finite pixels found for training at image index {image_index}!")
                
                model = Ridge(alpha=0.1) if method == "linear" else KernelRidge(alpha=0.1, kernel='rbf', gamma=0.01)
                
                sample_indices = np.random.choice(len(X_train), size=min(1000, len(X_train)), replace=False)
                model.fit(X_train[sample_indices], Y_train[sample_indices])
                
                pred_flat = model.predict(X_test)
                pred_band = pred_flat.reshape(height, width)
                
            forecast_bands.append(pred_band)
            
        reconstructed_background = np.dstack(forecast_bands)
        return data_cube[image_index], reconstructed_background

    def compute_cloud_mask(self, image_index, method="linear", n_clusters=10):
        """
        Executes background prediction, runs K-Means clustering, and automatically
        reclassifies the 10 raw clusters into 3 physical classes: Clear (0), Shadow (1), Cloud (2).
        """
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
        
        for cluster_id in range(n_clusters):
            cluster_mask = (raw_cluster_img == cluster_id)
            cluster_diff_values = signed_diff_red[cluster_mask]
            
            if len(cluster_diff_values) > 0:
                mean_cluster_diff = np.mean(cluster_diff_values)
                
                if mean_cluster_diff > cloud_threshold:
                    final_cloud_mask[cluster_mask] = 2  # CLOUD
                elif mean_cluster_diff < shadow_threshold:
                    final_cloud_mask[cluster_mask] = 1  # SHADOW
                else:
                    final_cloud_mask[cluster_mask] = 0  # CLEAR
                    
        return real_image_rgb, final_cloud_mask, background_rgb
    
    def get_official_reference(self, real_image_raw):
        """
        Extracts the official operator cloud mask from Landsat (QA_PIXEL) 
        or Sentinel (MSK_CLASSI) to act as a validation reference.
        Returns a mask where: 0 = Clear, 1 = Shadow/Cirrus, 2 = Cloud
        """
        height, width = real_image_raw.shape[1], real_image_raw.shape[2]
        reference_mask = np.zeros((height, width), dtype=np.uint8)
        
        if self.sat_system == "landsat":
            # QA_PIXEL is the last band (Index 7, so index 6 in 0-based NumPy)
            qa_pixel = real_image_raw[6].astype(np.uint16)
            
            is_cloud = (qa_pixel & (1 << 3)) > 0
            is_shadow = (qa_pixel & (1 << 4)) > 0
            
            reference_mask[is_shadow] = 1
            reference_mask[is_cloud] = 2
            
        else: # sentinel
            # Index 7: OPAQUE (6 in NumPy), Index 8: CIRRUS (7 in NumPy)
            opaque = real_image_raw[6]
            cirrus = real_image_raw[7]
            
            # Sentinel-2 Level-1C standard masks don't have a distinct native shadow band,
            # so we map thick clouds to 2 and thin cirrus clouds to 1
            reference_mask[cirrus == 1] = 1
            reference_mask[opaque == 1] = 2
            
        return reference_mask