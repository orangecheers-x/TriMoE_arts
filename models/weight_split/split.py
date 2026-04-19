import os
from safetensors import safe_open
from safetensors.torch import save_file


def split_model_parameters(checkpoint_dir, num_gpus=4, experts_per_gpu=16, num_splits=5):

    checkpoint_files = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.endswith('.safetensors')],
        key=lambda x: int(x.split('-')[1].split('.')[0])
    )


    gpu_params = {i: {} for i in range(num_gpus)}


    for checkpoint_file in checkpoint_files:
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        print(f"Processing {checkpoint_path}...")


        with safe_open(checkpoint_path, framework="pt") as f:
            for param_name in f.keys():
                param = f.get_tensor(param_name)


                if "mlp.experts" in param_name:

                    try:
                        expert_part = param_name.split("mlp.experts.")[1]
                        expert_idx = int(expert_part.split('.')[0])
                    except (IndexError, ValueError) as e:
                        print(f"无法解析专家编号: {param_name}")
                        raise


                    gpu_idx = expert_idx // experts_per_gpu
                    if gpu_idx >= num_gpus:
                        raise ValueError(f"专家编号{expert_idx}超出GPU数量限制")


                    gpu_params[gpu_idx][param_name] = param


                else:
                    for gpu_id in range(num_gpus):

                        if param_name not in gpu_params[gpu_id]:
                            gpu_params[gpu_id][param_name] = param


    save_dir = "/home/baify/syy/Qwen2-57B-A14B-Instruct-split/"
    for gpu_idx in range(num_gpus):
        params = gpu_params[gpu_idx]
        param_items = list(params.items())
        total_params = len(param_items)


        chunk_size = (total_params + num_splits - 1) // num_splits

        for split_idx in range(num_splits):
            start = split_idx * chunk_size
            end = min(start + chunk_size, total_params)
            chunk = dict(param_items[start:end])

            output_path = os.path.join(
                save_dir,
                f"gpu-{gpu_idx}-split-{split_idx}.safetensors"
            )
            save_file(chunk, output_path)
            print(f"GPU {gpu_idx} 分块 {split_idx} 已保存，包含 {len(chunk)} 个参数")


checkpoint_dir = "/mnt/lvm/baify/Qwen2-57B-A14B-Instruct"
split_model_parameters(checkpoint_dir)