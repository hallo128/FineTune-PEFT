import torch
from peft import PeftModel, PeftConfig
from modelscope import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

# 1. 加载PEFT配置（含基础模型名称）
MODEL_LoRA = './Qwen1.5-1.8B-Chat-LoRA'  # 训练好的本地lora模型保存地址
#MODEL_LoRA = "username/qwen-lora-adapter"  # lora已上传至 Hub（如 username/qwen-lora-adapter），可直接通过仓库名加载

peft_config = PeftConfig.from_pretrained(MODEL_LoRA)  
print(peft_config)  # 输出配置详情，如任务类型、LoRA的r值、目标模块等

# 2. 加载原始预训练模型（需与微调时的基础模型一致）
# 自动获取基础模型路径；如 "Qwen/Qwen1.5-1.8B-Chat"
# ============================================================================
# 不量化（法一）
# ============================================================================
# tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path)
# base_model = AutoModelForCausalLM.from_pretrained(
#     peft_config.base_model_name_or_path,  # 自动获取基础模型【由peft_config提取得到】
#     device_map="auto",  # 自动分配GPU/CPU
#     trust_remote_code=True  # Qwen等模型需开启
# )

# ============================================================================
# 使用量化（法二）
# 要与训练的时候量化保持一致
# ============================================================================
tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path)

quantization_config = BitsAndBytesConfig(load_in_8bit=True,
                                         llm_int8_threshold=200.0)
base_model = AutoModelForCausalLM.from_pretrained(
    peft_config.base_model_name_or_path,  # 自动获取基础模型【由peft_config提取得到】
    device_map="auto",   
    trust_remote_code=True,   
    quantization_config=quantization_config,
    dtype=torch.float16
)


# 3. 注入适配器参数（核心步骤）
peft_model = PeftModel.from_pretrained(base_model, MODEL_LoRA)
# 模型设为评估状态【推理】
peft_model.eval()

# 4. 推理（与普通模型调用方式一致）
inputs = tokenizer("有没有能够滋养肝肾、清热明目的中药。", return_tensors="pt").to("cuda")
# 昇腾NPU场景
#import torch_npu
#inputs = tokenizer("有没有能够滋养肝肾、清热明目的中药。", return_tensors="pt").to("npu:0")

outputs = peft_model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))