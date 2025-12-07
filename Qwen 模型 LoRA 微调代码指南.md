# Qwen 模型 LoRA 微调代码指南（初学者版）

## 一、代码整体目的

**使用 LoRA 技术对 Qwen 大语言模型进行微调**，让它学会回答特定领域的问题（从数据来看是中医问答）。

### 关键概念解释：

- **大语言模型（LLM）**：像 ChatGPT 一样能理解和生成文本的 AI 模型
- **微调（Fine-tuning）**：在预训练模型基础上，用特定数据继续训练，让模型适应新任务
- **LoRA（Low-Rank Adaptation）**：一种高效的微调技术，只训练模型的一小部分参数，节省显存和计算资源

---

## 二、代码结构概览

```
1. 导入库和依赖
2. 自定义数据集类（CustomDataset）
3. 加载模型和分词器
4. 配置 LoRA
5. 准备训练数据
6. 设置训练参数
7. 自定义训练器（处理损失计算）
8. 开始训练
9. 保存模型
```

---

## 三、详细说明

### 第一部分：导入库

```python
from torch.utils.data import Dataset
import json
import os
from modelscope import AutoTokenizer, AutoModelForCausalLM
import torch
from transformers import TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
```

**解释：**
- `Dataset`：PyTorch 的数据集基类，用于创建自定义数据集
- `json`：读取 JSON 格式的训练数据
- `os`：操作系统接口，用于检查文件是否存在
- `modelscope`：魔搭社区的模型库，可以方便地加载 Qwen 模型
- `torch`：PyTorch 深度学习框架
- `transformers`：Hugging Face 的 transformers 库，提供训练接口
- `peft`：参数高效微调库，提供 LoRA 功能

---

### 第二部分：自定义数据集类

这是代码的第一个核心部分，用于处理训练数据。

#### 2.1 类的基本结构

```python
class CustomDataset(Dataset):
    def __init__(self, data_path, tokenizer):
        # 初始化：加载数据文件和分词器
```

**解释：**
- `Dataset` 是 PyTorch 的数据集基类，我们的 `CustomDataset` 继承它
- `__init__` 是构造函数，在创建数据集对象时自动调用
- `data_path`：数据文件的路径（如 "data/cpmi.json"）
- `tokenizer`：分词器，将文本转换为模型能理解的数字（token ID）

#### 2.2 加载数据（第 15-16 行）

```python
self.data = json.load(open(data_path, 'r', encoding='utf-8'))
self.tokenizer = tokenizer
```

**解释：**
- 打开 JSON 文件，读取所有训练样本
- 数据格式示例：
  ```json
  {
    "instruction": "使用中医知识正确回答适合这个病例的中成药。",
    "input": "我前几天吃了很多食物，但肚子总是不舒服...",
    "output": "香砂六君丸可能适合治疗您的病症..."
  }
  ```

#### 2.3 获取数据长度（第 18-19 行）

```python
def __len__(self):
    return len(self.data)
```

**解释：**
- PyTorch 的 Dataset 需要知道有多少条数据
- 返回数据的数量

#### 2.4 获取单条数据（第 21-43 行）

这是数据集类的核心方法，每次训练时会被调用。

```python
def __getitem__(self, idx):
    example = self.data[idx]  # 获取第 idx 条数据
    formatted_example = self.format_example(example)  # 格式化数据
```

**接下来的步骤：**

1. **编码上下文（输入部分）**（第 25-31 行）
   ```python
   inputs = self.tokenizer(
       formatted_example["context"],  # 输入文本
       max_length=512,  # 最大长度 512 个 token
       truncation=True,  # 如果超过长度就截断
       padding='max_length',  # 不足长度就填充到 512
       return_tensors="pt"  # 返回 PyTorch 张量
   )
   ```
   
   **解释：**
   - `context` 是格式化后的输入，包含 instruction + input + "Answer: " 前缀
   - 模型只能处理固定长度的输入，所以统一处理成 512 个 token
   - `padding`：如果文本太短，用特殊符号（pad_token）填充

2. **编码目标输出**（第 33-39 行）
   ```python
   labels = self.tokenizer(
       formatted_example["target"],  # 目标输出（期望模型生成的内容）
       ...
   )
   ```
   
   **解释：**
   - `target` 是期望模型生成的答案
   - 同样编码成 512 长度的 token

3. **合并输入和标签**（第 41-43 行）
   ```python
   inputs['labels'] = labels['input_ids']
   return {key: val.squeeze() for key, val in inputs.items()}
   ```
   
   **解释：**
   - 将标签（labels）添加到输入字典中
   - `squeeze()` 移除多余的维度（从 [1, 512] 变成 [512]）
   - 返回包含 `input_ids`、`attention_mask`、`labels` 的字典

#### 2.5 格式化数据（第 45-54 行）

```python
def format_example(self, example: dict) -> dict:
    context = f"Instruction: {example['instruction']}\n"
    if example.get("input") and example["input"].strip():
        context += f"Input: {example['input']}\n"
    context += "Answer: "
    target = example["output"].strip()
    return {"context": context, "target": target}
```

**解释：**
- 将原始数据格式化成模型能理解的格式
- 输入格式：`Instruction: ...\nInput: ...\nAnswer: `
- 输出格式：直接是答案文本
- **为什么这样格式化？** Qwen 模型经过训练，知道看到 "Answer: " 后应该生成答案

**示例转换：**
```
原始数据：
{
  "instruction": "使用中医知识正确回答适合这个病例的中成药。",
  "input": "我肚子不舒服",
  "output": "香砂六君丸可能适合..."
}

格式化后：
context = "Instruction: 使用中医知识正确回答适合这个病例的中成药。\nInput: 我肚子不舒服\nAnswer: "
target = "香砂六君丸可能适合..."
```

---

### 第三部分：模型配置（第 56-87 行）

#### 3.1 指定模型和设备（第 58-62 行）

```python
MODEL = 'Qwen/Qwen1.5-1.8B-Chat'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

**解释：**
- `MODEL`：模型名称，这里使用的是 Qwen1.5 1.8B 的聊天版本
  - 1.8B 表示 18 亿参数，相对较小，适合在普通 GPU 上训练
- `device`：检查是否有 GPU，有就用 GPU（更快），没有就用 CPU（很慢）

#### 3.2 加载分词器（第 65-71 行）

```python
tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    trust_remote_code=True,  # 信任远程代码（模型可能有自定义代码）
    padding_side="right",  # 右填充（生成式模型的标准做法）
    pad_token=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True).eos_token
)
tokenizer.pad_token_id = tokenizer.eos_token_id
```

**解释：**
- **分词器（Tokenizer）**：将文本转换为数字的工具
  - 例如："你好" → [1234, 5678]
- `trust_remote_code=True`：允许执行模型自带的代码（某些模型需要）
- `padding_side="right"`：从右边填充（生成模型的标准）
- `pad_token`：填充符号，Qwen 使用 `eos_token`（结束符）作为填充符

**`pad_token` 在代码中的使用位置：**

`pad_token` 在代码中有三个关键使用场景：

1. **定义阶段**（第 69、71 行）：设置 pad_token 为 eos_token
   ```python
   pad_token=AutoTokenizer.from_pretrained(...).eos_token
   tokenizer.pad_token_id = tokenizer.eos_token_id
   ```

2. **数据编码阶段**（第 29、37 行）：自动使用 pad_token 填充短序列
   ```python
   inputs = self.tokenizer(
       formatted_example["context"],
       max_length=512,
       padding='max_length',  # ← 这里会自动使用 pad_token 填充
       ...
   )
   ```
   **作用**：当文本长度小于 512 时，在右侧用 pad_token 填充到 512
   
   **示例**：
   ```
   原始文本（50 个 token）：[token1, token2, ..., token50]
   填充后（512 个 token）：[token1, token2, ..., token50, pad, pad, pad, ..., pad]
                                                              ↑ 462 个 pad_token
   ```

3. **损失计算阶段**（第 150 行）：忽略 pad_token 位置的损失
   ```python
   loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
   ```
   **作用**：在计算损失时，忽略所有 pad_token 位置的损失
   
   **为什么重要？**
   - 填充位置没有真实标签，不应该参与损失计算
   - 如果不忽略，模型会被强制学习预测 pad_token，这是错误的
   - 只让模型学习真实内容部分的预测

#### 3.3 加载模型（第 74-80 行）

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    trust_remote_code=True,
    dtype=torch.float16 if device.type == "cuda" else torch.float32,
    device_map="auto" if device.type == "cuda" else None,
    low_cpu_mem_usage=True
)
```

**解释：**
- `AutoModelForCausalLM`：因果语言模型（用于文本生成）
- `dtype=torch.float16`：使用半精度浮点数（节省一半显存，速度更快）
- `device_map="auto"`：自动将模型分配到可用的 GPU
- `low_cpu_mem_usage=True`：减少 CPU 内存占用

#### 3.4 显存优化配置（第 83-87 行）

```python
if device.type == "cuda":
    model.supports_gradient_checkpointing = True
    model.gradient_checkpointing_enable()
    model.is_parallelizable = True
    model.model_parallel = True
```

**解释：**
- **梯度检查点（Gradient Checkpointing）**：
  - 训练时需要存储中间结果计算梯度
  - 这会占用大量显存
  - 梯度检查点用时间换空间：不存储中间结果，需要时重新计算
  - 可以节省约 50% 的显存

---

### 第四部分：LoRA 配置（第 89-102 行）

这是代码的第二个核心部分，配置如何高效微调模型。

```python
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,  # 任务类型：因果语言模型
    inference_mode=False,  # 训练模式（不是推理模式）
    r=8,  # 低秩维度（rank）
    lora_alpha=32,  # 缩放因子
    lora_dropout=0.1,  # Dropout 比率
    target_modules=["q_proj", "v_proj"],  # 目标模块
    bias="none",  # 不对偏置项进行 LoRA
)
model = get_peft_model(model, peft_config)
```

**LoRA 原理简单解释：**

1. **传统微调**：更新模型的所有参数（18 亿个参数）
   - 需要大量显存和时间

2. **LoRA 微调**：只训练少量新增的参数
   - 在原始权重旁边添加小的适配器（adapter）
   - 只训练这些适配器（可能只有几百万参数）
   - 节省显存和时间，效果接近全量微调

**参数解释：**

- `r=8`：低秩矩阵的维度
  - 越小参数越少（显存占用少），但可能效果略差
  - 8 是一个平衡值
  
- `lora_alpha=32`：缩放因子
  - 通常设为 r 的 4 倍
  - 控制 LoRA 的影响强度

- `lora_dropout=0.1`：随机丢弃 10% 的连接
  - 防止过拟合（模型死记硬背训练数据）

- `target_modules=["q_proj", "v_proj"]`：目标模块
  - 只在注意力层的查询（query）和值（value）投影层添加 LoRA
  - 注释中提到 `c_attn` 是另一种选择（Qwen1.5 的完整注意力层）

- `model.print_trainable_parameters()`：打印可训练参数数量
  - 通常只占总参数的 0.1%-0.5%

---

### 第五部分：数据集准备（第 104-111 行）

```python
data_path = "data/cpmi.json"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Data file not found: {data_path}")

train_dataset = CustomDataset(data_path, tokenizer)
print(f"Train dataset size: {len(train_dataset)}")
```

**解释：**
- 检查数据文件是否存在
- 创建数据集对象
- 打印数据集大小（知道有多少条训练数据）

---

### 第六部分：训练参数配置（第 114-136 行）

这是训练过程的"配置说明书"，告诉训练器如何训练。

```python
training_args = TrainingArguments(
    output_dir='./results',  # 输出目录
    num_train_epochs=50,  # 训练 50 轮
    per_device_train_batch_size=4,  # 每个设备批次大小
    gradient_accumulation_steps=8,  # 梯度累积步数
    ...
)
```

**关键参数详解：**

1. **批次大小相关**
   - `per_device_train_batch_size=4`：每个 GPU 每次处理 4 条数据
   - `gradient_accumulation_steps=8`：梯度累积 8 步再更新
   - **等效批次 = 4 × 8 = 32**
   - **为什么这样？** GPU 显存有限，无法一次处理 32 条，所以分 8 次累积

2. **学习率和优化**
   - `learning_rate=2e-4`：学习率 0.0002
     - 控制参数更新的步幅
     - 太大：训练不稳定，可能发散
     - 太小：训练太慢
   - `lr_scheduler_type="cosine"`：余弦学习率调度
     - 学习率从大逐渐变小（像余弦曲线）
   - `warmup_steps=200`：前 200 步逐渐增大学习率
     - 防止初期训练不稳定

3. **保存和日志**
   - `save_strategy="epoch"`：每个 epoch 保存一次模型
   - `save_total_limit=3`：最多保留 3 个检查点（节省空间）
   - `logging_steps=100`：每 100 步打印一次训练日志
   - `report_to="tensorboard"`：使用 TensorBoard 可视化训练过程

4. **其他优化**
   - `fp16=True`：使用半精度（节省显存，加速）
   - `weight_decay=0.01`：权重衰减（L2 正则化，防止过拟合）
   - `dataloader_num_workers=4`：使用 4 个进程加载数据（加速）

---

### 第七部分：自定义训练器（第 139-156 行）

这里需要处理一个关键问题：**因果语言模型的损失计算**。

```python
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
```

**问题背景：**
- 因果语言模型（如 GPT、Qwen）是**自回归**的
- 用前 n 个 token 预测第 n+1 个 token
- 所以标签需要**向前偏移 1 位**

**代码解析：**

1. **标签偏移**（第 146-147 行）
   ```python
   shift_logits = logits[..., :-1, :].contiguous()  # 去掉最后一个预测
   shift_labels = labels[..., 1:].contiguous()  # 去掉第一个标签
   ```
   
   **示例理解：**
   ```
   输入序列： [token1, token2, token3, token4]
   模型预测： [pred2, pred3, pred4, pred5]  ← 用 logits[:-1] 得到
   实际标签： [token2, token3, token4, token5]  ← 用 labels[1:] 得到
   ```
   
   这样就能对齐：用 token1 预测 token2，用 token2 预测 token3...

2. **忽略填充符**（第 150-154 行）
   ```python
   loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
   loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), 
                   shift_labels.view(-1))
   ```
   
   **解释：**
   - `ignore_index`：忽略填充符（pad_token）的损失
   - 因为我们用 pad_token 填充了短序列，这些位置不应该计算损失
   - 只计算真实内容位置的损失

---

### 第八部分：开始训练（第 159-166 行）

```python
trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

print("Starting training...")
trainer.train()
```

**解释：**
- 创建训练器对象，传入模型、参数、数据集
- 调用 `train()` 开始训练
- 训练过程中会：
  - 自动前向传播
  - 计算损失
  - 反向传播更新参数
  - 保存检查点
  - 打印日志

---

### 第九部分：保存模型（第 169-177 行）

```python
save_directory = './Qwen1.5-1.8B-Chat-LoRA'
os.makedirs(save_directory, exist_ok=True)

model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)

print(f"Training completed! Model saved to: {save_directory}")
```

**解释：**
- 创建保存目录
- 保存 LoRA 权重（只有几 MB，不是完整的 18 亿参数）
- 保存分词器
- 保存配置文件

**重要提示：**
- LoRA 微调只保存适配器权重，不是完整模型
- 使用时需要加载基础模型 + LoRA 权重

---

## 四、训练流程总结

```
1. 加载数据 → 2. 格式化数据 → 3. 编码成 token
     ↓
4. 加载预训练模型 → 5. 添加 LoRA 适配器
     ↓
6. 配置训练参数 → 7. 开始训练
     ↓
8. 每个 epoch：
   - 遍历所有数据
   - 计算损失
   - 更新 LoRA 参数
   - 保存检查点
     ↓
9. 保存最终模型
```

---

## 五、关键概念总结

### 1. Token 和 Tokenization
- **Token**：模型处理的最小单位（可能是词、字或子词）
- **Tokenization**：将文本转换为 token ID 的过程

### 2. Batch 和 Epoch
- **Batch（批次）**：一次处理多条数据
- **Epoch（轮次）**：完整遍历一次所有训练数据
- **Step（步）**：处理一个 batch 算一步

### 3. 损失函数（Loss）
- 衡量模型预测与真实答案的差距
- 越小越好
- CrossEntropyLoss：多分类问题的标准损失函数

### 4. 学习率（Learning Rate）
- 控制参数更新的步幅
- 太大：训练不稳定
- 太小：训练太慢

### 5. 梯度累积（Gradient Accumulation）
- 显存不足时的技巧
- 多次前向传播累积梯度，再一次性更新参数

---

## 六、常见问题和调试建议

### 1. 显存不足（CUDA out of memory）
- 减小 `per_device_train_batch_size`
- 增加 `gradient_accumulation_steps`（保持等效批次不变）
- 启用 `gradient_checkpointing`
- 使用更小的 `r` 值

### 2. 训练不收敛
- 检查学习率（可能太大或太小）
- 检查数据格式是否正确
- 查看损失值是否正常下降

### 3. 过拟合
- 增加 `lora_dropout`
- 增加 `weight_decay`
- 减少训练轮数

---

## 七、扩展学习资源

1. **LoRA 论文**：LoRA: Low-Rank Adaptation of Large Language Models
2. **Transformers 文档**：https://huggingface.co/docs/transformers
3. **PEFT 文档**：https://huggingface.co/docs/peft

---

## 总结

这段代码实现了一个完整的 LoRA 微调流程：
- 使用自定义数据集类处理数据
- 加载 Qwen 预训练模型
- 配置 LoRA 高效微调
- 自定义损失函数处理因果语言模型的特点
- 训练并保存模型

对于初学者，建议：
1. 先运行代码，观察训练过程
2. 理解每个参数的作用
3. 尝试修改参数，观察效果变化
4. 逐步深入理解底层原理

祝你学习顺利！🚀

