import numpy as np
from projects.mmdet3d_plugin.datasets.pipelines.load_sdmap import LoadSDMapFromOSM

def test():
    loader = LoadSDMapFromOSM()
    # 找一个真实的 NuScenes 坐标和四元数（从你之前的日志里抓的）
    mock_results = {
        'map_location': 'singapore-onenorth',
        'ego2global_translation': [385.0, 422.0, 0.0],
        'ego2global_rotation': [0.707, 0, 0, 0.707] # w, x, y, z
    }
    
    out = loader(mock_results)
    sd_map = out['sd_map_vectors']
    
    print("\n============ SD Map 真实提取测试 ============")
    print("Shape:", sd_map.shape)
    
    # 随便找一条非零的线打印出来看看
    for i in range(100):
        if np.abs(sd_map[i]).sum() > 0:
            print(f"提取到了真实的地图坐标！第 {i} 条线的前两个点：\n", sd_map[i, :2, :])
            break
    print("===========================================\n")

if __name__ == '__main__':
    test()