from safetensors import safe_open
import sys

def inspect_safetensors_file(file_path):
    try:
        with safe_open(file_path, framework="pt") as f:
            print(f"文件 '{file_path}' 包含 {len(f.keys())} 个参数：")
            print("-" * 80)


            for idx, key in enumerate(f.keys(), 1):

                tensor = f.get_tensor(key)

                print(f"{idx}. {key}")
                print(f"   维度：{list(tensor.shape)}")
                print(f"   数据类型：{tensor.dtype}")
                print(f"   设备：{tensor.device}")
                print("-" * 80)

    except Exception as e:
        print(f"读取文件失败：{str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    file_path = "/home/baify/syy/Qwen2-57B-A14B-Instruct/model-00001-of-00029.safetensors"
    inspect_safetensors_file(file_path)