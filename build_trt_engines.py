import onnx
import subprocess
import os

# 配置您的 ONNX 路径
ONNX_DIR = "./model/model_0.6B"
MODELS = {
    "conv_frontend": "conv_frontend.onnx",
    "encoder": "encoder.onnx",
    "decoder": "decoder.onnx"
}

# 核心！定义您模型中动态维度的 Min, Opt, Max 范围
# 这里的配置对应语音约 1秒~60秒 的动态范围，以及最大 512 的序列长度
DYNAMIC_MAP = {
    "batch": (1, 1, 1),
    "n_frames": (16, 3000, 6000),         # 前端音频特征帧数
    "n_audio_tokens": (1, 1500, 3000),    # 经过卷积后的音频 Token 数
    "seq": (1, 128, 512),                   # 文本生成的序列长度（1 适用于单步 Decode）
    "max_total_len": (512, 512, 512)      # 代码中默认导出的 args.max_total_len
}

def get_trt_shape_strings(onnx_path):
    print(f"[*] Parsing ONNX: {onnx_path}")
    # 增加 load_external_data=False 避免在解析庞大的 decoder 时耗尽内存
    model = onnx.load(onnx_path, load_external_data=False)
    
    min_shapes, opt_shapes, max_shapes = [], [], []
    
    for inp in model.graph.input:
        name = inp.name
        min_s, opt_s, max_s = [], [], []
        
        for dim in inp.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                # 静态维度
                val = str(dim.dim_value)
                min_s.append(val); opt_s.append(val); max_s.append(val)
            else:
                # 动态维度
                dim_name = dim.dim_param
                if dim_name in DYNAMIC_MAP:
                    min_s.append(str(DYNAMIC_MAP[dim_name][0]))
                    opt_s.append(str(DYNAMIC_MAP[dim_name][1]))
                    max_s.append(str(DYNAMIC_MAP[dim_name][2]))
                else:
                    # 兜底默认值
                    print(f"[!] Warning: Unknown dynamic axis '{dim_name}' in {name}, using 1x128x256")
                    min_s.append("1"); opt_s.append("128"); max_s.append("256")
                    
        min_shapes.append(f"{name}:{'x'.join(min_s)}")
        opt_shapes.append(f"{name}:{'x'.join(opt_s)}")
        max_shapes.append(f"{name}:{'x'.join(max_s)}")
        
    return ",".join(min_shapes), ",".join(opt_shapes), ",".join(max_shapes)

def build_engine(model_key, onnx_filename):
    onnx_path = os.path.join(ONNX_DIR, onnx_filename)
    engine_path = os.path.join(ONNX_DIR, f"{model_key}.engine")
    
    if not os.path.exists(onnx_path):
        print(f"[!] Error: {onnx_path} not found. Skip.")
        return

    min_sh, opt_sh, max_sh = get_trt_shape_strings(onnx_path)
    
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes={min_sh}",
        f"--optShapes={opt_sh}",
        f"--maxShapes={max_sh}"
    ]
    
    # 针对不同模块应用不同的精度策略
    if model_key == "decoder":
        print(f"\n[{model_key}] 采用纯 FP32 精度进行编译...")
        # TensorRT 默认即为 FP32，无需添加额外参数
    else:
        print(f"\n[{model_key}] 采用 FP16 精度进行编译...")
        cmd.append("--fp16")
    
    print(f"\n[{model_key}] Executing trtexec command:\n" + " ".join(cmd) + "\n")
    subprocess.run(cmd, check=True)
    print(f"\n[+] Successfully built: {engine_path}\n")

if __name__ == "__main__":
    for key, filename in MODELS.items():
        build_engine(key, filename)