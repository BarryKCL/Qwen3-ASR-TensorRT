import os
import sys
import time
import torch
import librosa
import numpy as np
import tensorrt as trt
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

sys.path.insert(0, "./")

def _register_qwen3_asr():
    try:
        from qwen3_asr import Qwen3ASRConfig, Qwen3ASRProcessor
        AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
        AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)
    except Exception as e:
        pass

def _resolve_audio_token_and_id(tok, proc):
    candidates = []
    for holder in (getattr(proc, "tokenizer", None), tok):
        if holder is None: continue
        v = getattr(holder, "audio_token", None)
        if isinstance(v, str) and v: candidates.append(v)
    candidates.append("<|audio_pad|>")
    seen = set()
    for token in candidates:
        if token in seen: continue
        seen.add(token)
        tid = tok.convert_tokens_to_ids(token)
        if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
            return token, int(tid)
    return "<|audio_pad|>", 151676

# ==========================================
# 1. 纯 TensorRT 引擎封装 (支持 BF16)
# ==========================================
class TRTEngine:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, "")
        print(f"Loading TRT engine: {engine_path} ...")
        with open(engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        
        # 加入 BF16 映射
        self.dtype_map = {
            trt.DataType.FLOAT: torch.float32, 
            trt.DataType.HALF: torch.float16,
            trt.DataType.BF16: torch.bfloat16,  
            trt.DataType.INT32: torch.int32, 
            trt.DataType.INT64: torch.int64, 
            trt.DataType.BOOL: torch.bool
        }

    def __call__(self, **inputs):
        casted_inputs = {}
        for name, tensor in inputs.items():
            trt_dtype = self.engine.get_tensor_dtype(name)
            pt_dtype = self.dtype_map[trt_dtype]
            tensor = tensor.contiguous()
            if tensor.dtype != pt_dtype: tensor = tensor.to(pt_dtype)
            casted_inputs[name] = tensor
            self.context.set_input_shape(name, tuple(tensor.shape))
            
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = self.context.get_tensor_shape(name)
                trt_dtype = self.engine.get_tensor_dtype(name)
                outputs[name] = torch.empty(tuple(shape), dtype=self.dtype_map[trt_dtype], device="cuda")
                
        for name, tensor in casted_inputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
            
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

# ==========================================
# 2. 主程序流水线
# ==========================================
def main():
    model_dir = "./Qwen3-ASR-0.6B"
    engine_dir = "./model/model_0.6B"
    wav_path = "./test_wavs/dia_hunan.wav" 
    max_new_tokens = 100 
    
    print("\n[1/4] 初始化 Processor 与模型环境...")
    _register_qwen3_asr()
    
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, fix_mistral_regex=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, fix_mistral_regex=True)
    audio_token, audio_token_id = _resolve_audio_token_and_id(tok, processor)
    
    print("[2/4] 加载 100% 纯 TensorRT 引擎...")
    conv_frontend = TRTEngine(os.path.join(engine_dir, "conv_frontend.engine"))
    encoder = TRTEngine(os.path.join(engine_dir, "encoder.engine"))
    decoder = TRTEngine(os.path.join(engine_dir, "decoder.engine"))
    
    print("[3/4] 构建多模态 Prompt 与特征提取...")
    audio, sr = librosa.load(wav_path, sr=16000)
    min_samples = 2560 
    if len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)), mode='constant')

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]}
    ]
    
    try:
        text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except ValueError:
        text_prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nAudio 1: {audio_token}\n<|im_end|>\n<|im_start|>assistant\n"

    inputs = processor(
        text=[text_prompt],
        audio=[audio],
        sampling_rate=16000,
        padding=True,
        return_tensors="pt"
    )
    
    input_features = inputs.input_features.to("cuda", dtype=torch.float32)
    input_ids = inputs.input_ids.to("cuda", dtype=torch.int64)
    attention_mask = inputs.attention_mask.to("cuda", dtype=torch.int64)

    mel_input = input_features.transpose(1, 2).contiguous()
    conv_out = conv_frontend(input_features=mel_input)["conv_output"]
    
    B, T_conv, C = conv_out.shape
    feature_attention_mask = torch.ones((B, T_conv), dtype=torch.bool, device="cuda")
    audio_features = encoder(input_features=conv_out, feature_attention_mask=feature_attention_mask)["audio_features"]
    
    A_len = (input_ids == audio_token_id).sum().item()
    if A_len > 0:
        audio_features = audio_features[:, :A_len, :].contiguous()

    print("\n[4/4] 🚀 进入高速解码循环 (纯 TRT 方案)...")
    eos_token_id = tok.eos_token_id
    
    L = 28
    max_len = 512
    caches = {}
    for i in range(L):
        # 引擎已将外部接口保持在 Float32（或BF16），底层 TRTEngine 会自动做 dtype 对齐
        caches[f"cache_key_{i}"] = torch.zeros((1, max_len, 8, 128), device="cuda", dtype=torch.float32)
        caches[f"cache_value_{i}"] = torch.zeros((1, max_len, 8, 128), device="cuda", dtype=torch.float32)

    # ---------- 预填充阶段 ----------
    S0 = input_ids.shape[1]
    cache_position = torch.arange(0, S0, device="cuda", dtype=torch.int64)
    
    dec_inputs = {
        "input_ids": input_ids,
        "audio_features": audio_features,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        **caches
    }
    dec_outs = decoder(**dec_inputs)
    
    cur_len = 0
    for i in range(L):
        caches[f"cache_key_{i}"][:, cur_len:cur_len+S0, :, :] = dec_outs[f"key_delta_{i}"]
        caches[f"cache_value_{i}"][:, cur_len:cur_len+S0, :, :] = dec_outs[f"value_delta_{i}"]
    cur_len += S0

    next_token = dec_outs["logits"][:, -1, :].argmax(dim=-1).unsqueeze(-1).to(torch.int64)
    input_ids = next_token
    attention_mask = torch.ones((1, 1), device="cuda", dtype=torch.int64)
    cache_position = torch.tensor([cur_len], device="cuda", dtype=torch.int64)
    
    generated_ids = [next_token.item()]
    start_time = time.time()
    
    # ---------- 流式生成阶段 ----------
    for step in range(max_new_tokens - 1):
        if eos_token_id is not None and generated_ids[-1] == eos_token_id:
            break
            
        dec_inputs = {
            "input_ids": input_ids,
            "audio_features": audio_features,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            **caches
        }
        dec_outs = decoder(**dec_inputs)
        
        next_token = dec_outs["logits"][:, -1, :].argmax(dim=-1).unsqueeze(-1).to(torch.int64)
        generated_ids.append(next_token.item())
        
        for i in range(L):
            caches[f"cache_key_{i}"][:, cur_len:cur_len+1, :, :] = dec_outs[f"key_delta_{i}"]
            caches[f"cache_value_{i}"][:, cur_len:cur_len+1, :, :] = dec_outs[f"value_delta_{i}"]
            
        cur_len += 1
        input_ids = next_token
        cache_position = torch.tensor([cur_len], device="cuda", dtype=torch.int64)
        
    end_time = time.time()
    
    text = tok.decode(generated_ids, skip_special_tokens=True).replace("\ufffd", "")
    
    print("\n" + "="*55)
    print(f"🎙️ 转写结果: {text}")
    print(f"⏱️ 纯生成耗时: {end_time - start_time:.3f} 秒 (生成 {len(generated_ids)} 词)")
    print("="*55 + "\n")

if __name__ == "__main__":
    main()