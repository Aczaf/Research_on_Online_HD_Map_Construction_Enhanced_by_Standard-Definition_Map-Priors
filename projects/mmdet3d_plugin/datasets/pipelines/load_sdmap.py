import os
import sys
import numpy as np
import torch
import geopandas as gpd
from shapely.geometry import box, MultiLineString
from mmdet.datasets.builder import PIPELINES

# 解决导包问题
osm_path = os.path.abspath(os.path.join(os.getcwd(), 'data', 'data_osm'))
if osm_path not in sys.path:
    sys.path.append(osm_path)

try:
    from geo_opensfm import TopocentricConverter
    from nuscenes.eval.common.utils import quaternion_yaw, Quaternion
    from shapely import affinity
except ImportError:
    print("Warning: 某些依赖库导入失败，请检查路径。")

@PIPELINES.register_module()
class LoadSDMapFromOSM(object):
    def __init__(self, 
                 data_osm_root='data/data_osm', 
                 map_range=[-51.2, -51.2, 51.2, 51.2], 
                 max_polylines=100, 
                 num_points=20):

        self.data_osm_root = data_osm_root
        self.map_range = map_range
        self.max_polylines = max_polylines
        self.num_points = num_points
        self.patch_size = [map_range[2] - map_range[0], map_range[3] - map_range[1]]

        # NuScenes 四个城市的中心经纬度（前人给出的宝贵参数）
        self.map_origin = {
            'boston-seaport':           (42.336849169438615, -71.05785369873047, 0.),
            'singapore-onenorth':       (1.2882100868743724, 103.78475189208984, 0.),
            'singapore-hollandvillage': (1.2993652317780957, 103.78217697143555, 0.),
            'singapore-queenstown':     (1.2782562240223188, 103.76741409301758, 0.)
        }

        # 我们需要的地图线类型
        self.options = [
            'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 
            'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link',
            'living_street', 'road'
        ]

        # 缓存内存：只在主进程初始化一次，极快！
        self.sd_maps_cache = {}
        print("=> 正在预加载并转换 SD Map (经纬度转局部坐标)...")
        for loc in self.map_origin.keys():
            lat, lon, alt = self.map_origin[loc]
            shp_path = os.path.join(self.data_osm_root, 'osm', f'{loc}.shp')
            
            if os.path.exists(shp_path):
                sd_map = gpd.read_file(shp_path)
                # 过滤出道路
                sd_map = sd_map[sd_map['type'].isin(self.options)]
                
                # 初始化经纬度到米级坐标的转换器
                converter = TopocentricConverter(lat, lon, alt)
                sd_map_topo_list = []
                for _, row in sd_map.iterrows():
                    tmp_sd_data = list(row.geometry.coords)
                    # lonlat[1] 是纬度，lonlat[0] 是经度
                    tmp_sd_data_topo = [converter.to_topocentric(lonlat[1], lonlat[0], 0.)[:2] for lonlat in tmp_sd_data]
                    sd_map_topo_list.append(tmp_sd_data_topo)
                
                # 存入缓存，这是一个基于城市原点的超大 MultiLineString，单位已经是【米】了！
                self.sd_maps_cache[loc] = MultiLineString(sd_map_topo_list)
        print("=> SD Map 预加载完成！")

    def _add_noise(self, polylines):
        """动态随机 GPS 漂移"""
        rand_prob = np.random.rand()
        if rand_prob < 0.5:
            return polylines
        elif rand_prob < 0.9:
            noise_x = np.random.uniform(-1.5, 1.5)
            noise_y = np.random.uniform(-1.5, 1.5)
        else:
            noise_x = np.random.choice([np.random.uniform(-3.0, -1.5), np.random.uniform(1.5, 3.0)])
            noise_y = np.random.choice([np.random.uniform(-3.0, -1.5), np.random.uniform(1.5, 3.0)])
        translation_noise = np.array([[[noise_x, noise_y]]])
        return polylines + translation_noise

    def _resample_line(self, line, num_points):
        """线性插值，将一条线固定为 num_points 个点"""
        if len(line) == 1:
            return np.repeat(line, num_points, axis=0)
        diffs = np.diff(line, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        cum_dists = np.concatenate([[0], np.cumsum(dists)])
        total_dist = cum_dists[-1]
        if total_dist == 0:
            return np.repeat(line[:1], num_points, axis=0)
        sample_dists = np.linspace(0, total_dist, num_points)
        x_interp = np.interp(sample_dists, cum_dists, line[:, 0])
        y_interp = np.interp(sample_dists, cum_dists, line[:, 1])
        return np.stack([x_interp, y_interp], axis=1)

    def get_patch_coord(self, patch_box, patch_angle=0.0):
        """生成自车周围的一个旋转框（用于裁剪地图）"""
        patch_x, patch_y, patch_h, patch_w = patch_box
        x_min = patch_x - patch_w / 2.0
        y_min = patch_y - patch_h / 2.0
        x_max = patch_x + patch_w / 2.0
        y_max = patch_y + patch_h / 2.0
        patch = box(x_min, y_min, x_max, y_max)
        patch = affinity.rotate(patch, patch_angle, origin=(patch_x, patch_y), use_radians=False)
        return patch

    def __call__(self, results):
      location = results['map_location']
      translation = results['ego2global_translation']
      rotation = results['ego2global_rotation']
  
      # 获取自车在这个城市中的绝对物理坐标 (X, Y) 和 朝向角
      map_pose = translation[:2]
      rot_quat = Quaternion(rotation)
      patch_angle = quaternion_yaw(rot_quat) / np.pi * 180
  
      # 以自车为中心，画一个 102.4m * 102.4m 的感知框
      patch_box = (map_pose[0], map_pose[1], self.patch_size[1], self.patch_size[0]) # NuScenes 是 H, W
      patch_polygon = self.get_patch_coord(patch_box, patch_angle)
  
      osm_map = self.sd_maps_cache.get(location, None)
      processed_polylines = []
  
      if osm_map is not None:
          for geom_line in osm_map.geoms:
              if geom_line.is_empty:
                  continue
              # 切割出在这个框里的路
              new_line = geom_line.intersection(patch_polygon)
              if not new_line.is_empty:
                  # 关键一步：把这条线的坐标原点拉到自车身上，并跟自车朝向对齐！
                  new_line = affinity.rotate(new_line, -patch_angle, origin=(map_pose[0], map_pose[1]), use_radians=False)
                  new_line = affinity.affine_transform(new_line, [1.0, 0.0, 0.0, 1.0, -map_pose[0], -map_pose[1]])
                  
                  # 此时，这条线就是完美的局部 Ego 坐标了！[-51.2, 51.2]
                  if new_line.geom_type == 'MultiLineString':
                      for single in new_line.geoms:
                          line_arr = np.array(single.coords)
                          if len(line_arr) > 0:
                              processed_polylines.append(self._resample_line(line_arr, self.num_points))
                  elif new_line.geom_type == 'LineString':
                      line_arr = np.array(new_line.coords)
                      if len(line_arr) > 0:
                          processed_polylines.append(self._resample_line(line_arr, self.num_points))
  
      #print(f"\n\033[92m Ego 位置: {map_pose[0]:.1f}, {map_pose[1]:.1f} | 真实切出了 {len(processed_polylines)} 条道路！\033[0m")
      
      # ========== 新的 Padding 逻辑 ==========
      # 1. 先把切出来的【真实有效线段】组合起来
      if len(processed_polylines) > 0:
          valid_polylines = np.stack(processed_polylines, axis=0)
          
          # 2. 【仅对有效的真线】注入 GPS 漂移噪声！
          valid_polylines = self._add_noise(valid_polylines)
      else:
          valid_polylines = np.empty((0, self.num_points, 2))
  
      # 3. 截断或用【纯粹的 0.0】进行 Padding 补齐
      if valid_polylines.shape[0] >= self.max_polylines:
          final_polylines = valid_polylines[:self.max_polylines]
      else:
          # 这里的 0.0 绝对不能被加噪声，否则 Head 里的 Mask 会失效
          pad = np.zeros((self.max_polylines - valid_polylines.shape[0], self.num_points, 2))
          final_polylines = np.concatenate([valid_polylines, pad], axis=0)
  
      if np.random.rand() < 0.3:
            final_polylines = np.zeros_like(final_polylines)
      results['sd_map_vectors'] = final_polylines.astype(np.float32)
  
      return results
      
      