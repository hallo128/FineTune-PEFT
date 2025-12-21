# FineTune-PEFT

#### 介绍
用PEFT进行微调lora，并进行量化保存

#### 软件架构
仓库代码说明
- data：微调数据（中医数据集 json文件）
    - 中医数据集 CPMI-ChatGLM：https://github.com/liucann/CPMI-ChatGLM/tree/main

- py_code：.py文件
    便于整体执行，查看整体效果
    - 0_qween_infer.py  ：本地调用qween大模型
- jupyter_code：notebook文件
    便于逐行学习
- requirements.txt：安装依赖文件

#### 安装教程

1. 运行环境要求：

CPU ：16 核心
内存：120 GB
GPU ：NVIDIA GeForce RTX 4090, 1

2. 下载仓库

```
git clone https://gitee.com/hallo128/finetune-peft.git
cd ./finetune-peft/
```

3. 安装环境依赖

```
pip install -r requirements.txt
```

python库及版本

| 库           | 版本         |
| ------------ | ------------ |
| transformers | 4.57.3       |
| torch        | 2.8.0+cu128  |
| torchvision  | 0.23.0+cu128 |
| peft         | 0.18.0       |
| modelscope   | 1.32.0       |
| bitsandbytes | 0.48.2       |

4. 代码调用

```shell
cd ./py_code/

# 1.本地调用Qwen1.5-1.8B-Chat
python 0_qwen_infer.py 

# 2.微调lora
python 1_finetune_qwen_lora.py
# 训练好的数据会保存到这个目录下：Qwen1.5-1.8B-Chat-LoRA

# 3.运行微调好的模型
python 2_finetune_qwen_infer.py
```

5. 兼容昇腾NPU场景

（1）安装torch_npu

官网：[安装torch_npu插件](https://www.hiascend.com/document/detail/zh/Pytorch/600/configandinstg/instg/insg_0006.html#ZH-CN_TOPIC_0000002137976292__section1716434319576)

![torch_npu](./readme_img/torch_npu.png)

安装命令：

```shell
# 下载插件包
wget https://gitee.com/ascend/pytorch/releases/download/v6.0.0-pytorch2.4.0/torch_npu-2.4.0.post2-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
# 安装命令
pip3 install torch_npu-2.4.0.post2-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
```



#### 使用说明

#### 0. 大模型本地调用（qwen）

##### 1）模型下载

在下载模型的时候，会进行HTTP连接，从云端模型库拉取。

- transformers：从国外的huggingface拉取（可能网络连接有问题）
- modelscope：从国内的魔搭社区拉取【推荐】

```python
# 从huggingface拉取模型
from transformers import AutoModelForCausalLM, AutoTokenizer

# 从魔搭社区拉取模型
from modelscope import AutoModelForCausalLM, AutoTokenizer
```

模型下载默认地址：（大概3-4分钟）

> /root/.cache/modelscope/hub/models/Qwen/Qwen1.5-1.8B-Chat

![model_cache](./readme_img/model_cache.png)

##### 2）模型名

```python
MODEL = 'Qwen/Qwen1.5-1.8B-Chat' # 官方模型地址
```

魔搭社区 -> 模型库 -> 搜索：**Qwen1.5-1.8B-Chat**

模型库：https://www.modelscope.cn/models

Qwen1.5-1.8B-Chat模型：https://www.modelscope.cn/models/Qwen/Qwen1.5-1.8B-Chat

![01](./readme_img/01.png)

##### 3）数据格式

中医数据集

CPMI-ChatGLM：https://github.com/liucann/CPMI-ChatGLM/tree/main

- instruction: 指令，告诉模型要做什么任务

- input: 用户输入的问题或内容
- output：输出

例子：

```json
{
  "instruction": "使用中医知识正确回答适合这个病例的中成药。",
  "input": "我前几天吃了很多食物，但肚子总是不舒服，咕咕响，还经常嗳气反酸，大便不成形，脸色也差极了。",
  "output": "香砂六君丸可能适合治疗您的病症。以下是香砂六君丸的详细说明书：【主要成分】木香、砂仁、党参、炒白术、茯苓、炙甘草、陈皮、姜半夏、生姜、大枣。【性状】本品为棕色的浓缩丸；气微香、辛或气微香，味微甜、辛。【规格】300丸。【功能主治】益气健脾，和胃。用于脾虚气滞，消化不良，嗳气食少，脘腹胀满，大便溏泄。【用法用量】口服，一次12丸，一日3次。【不良反应】尚不明确。【生产企业】仲景宛西制药股份有限公司。【注意事项】1、忌食生冷油腻不易消化食物。 2、不适用于口干、舌少津、大便干者。 3、不适用于急性胃肠炎、主要表现为恶心、呕吐、大便水泻频频，脘腹作痛。 4、小儿用法用量，请咨询医师或药师。 5、服药三天症状无改善，或出现其他症状时，应立即停用并到医院诊治。 6、对本品过敏者禁用，过敏体质者慎用。 7、本品性状发生改变时禁止使用。 8、儿童必须在成人监护下使用。 9、请将本品放在儿童不能接触的地方。 10、如正在使用其他药品，使用本品前请咨询医师或药师。11、孕妇忌服。"
}
```

训练的时候，会把 **instruction 和 input 组合成完整的提示词（字符串） content **。

```
"Instruction: 使用中医知识正确回答适合这个病例的中成药。\nInput: 我前几天吃了很多食物，但肚子总是不舒服，咕咕响，还经常嗳气反酸，大便不成形，脸色也差极了。\nAnswer: "
```

  这个格式告诉模型：

- 任务是什么（Instruction）

- 具体问题是什么（Input）

- 请在这里生成答案（Answer: 后面）

##### **4）模型调用**

###### 步骤1：构建提示词（content）

把数据中的 **instruction 和 input 组合成完整的提示词（字符串） content **。

###### 步骤2：tokenizer 分词器

将文本content 转换为模型可以理解的数字 **inputs.input_ids**。

###### 步骤3：使用模型生成回答

model.generate(): 模型的核心生成函数，根据输入生成文本。

###### 步骤4：Decode 将数字序列转换回人类可读的文本

tokenizer.decode(): 将模型生成的数字序列（token IDs）转换回文本。

> 输入：outputs[0] = [101, 7592, 2088, 2345, 6789, 102]
>
> 输出：answer = "Instruction: ...\nInput: ...\nAnswer: ..."

**answer** 包含完整的 context + 生成的回答。

![infer1](./readme_img/infer1.png)

#### 1. lora微调训练 & 量化

##### 1）LoRA 是什么？

LoRA 是一种参数高效的微调方法。

原理：不直接修改原始模型参数，而是添加小的可训练矩阵。

优势：显存占用少、训练速度快、只保存少量额外参数。

- 全量微调方法：重新装修整个房子（训练所有参数）；

- LoRA 方法：只添加一些可移动的装饰品（训练少量参数）；

- 结果：效果相似，但成本低得多。

###### 为什么使用 LoRA？

全量微调需要训练所有参数，显存需求大；LoRA 只训练少量参数，显存需求小，训练后的模型文件小，只需要保存 LoRA 权重。

##### 2）关键参数说明

###### r: 低秩分解的秩（rank）

选择建议：

- 显存有限：r=4 或 r=8

- 平衡效果和效率：r=8 或 r=16

- 追求更好效果：r=32 或 r=64

> 含义：
>
> - LoRA 通过低秩分解来近似权重更新
>
> - r 决定了低秩矩阵的维度
>
> - r 越大，可训练参数越多，表达能力越强，但显存占用也越大   
>
> 例子：
>
> - r=8: 使用较小的低秩矩阵，参数少，训练快
>
> - r=16: 使用较大的低秩矩阵，参数多，可能效果更好
>
> - r=64: 更大的矩阵，接近全量微调的效果
>
>     
>
> 实际影响：
>
> 如果原始权重矩阵是 1024x1024（约 100 万参数）
>
> - 全量微调：需要训练 100 万参数
>
> - LoRA (r=8)：只需要训练 1024 x 8 + 8 x 1024 = 16,384 参数（约 1.6%）
>



###### lora_alpha: LoRA 的缩放因子

选择建议：
- 通常 alpha = 2*r 或 4*r
- alpha 太大可能导致训练不稳定
- alpha 太小可能导致 LoRA 影响不足

```
作用：控制 LoRA 权重对原始模型的影响程度
原理：
- LoRA 的最终权重 = 原始权重 + (LoRA_B @ LoRA_A) * (alpha / r)
- alpha 越大，LoRA 的影响越大
- 通常 alpha 设为 r 的 2-4 倍

例子：
- r=8, alpha=16: 缩放因子 = 16/8 = 2
- r=8, alpha=32: 缩放因子 = 32/8 = 4（当前设置）
- r=8, alpha=64: 缩放因子 = 64/8 = 8
```



###### target_modules: 目标模块（要应用 LoRA 的模块）

指定在模型的哪些层应用 LoRA。

选择建议：
- 显存有限：只选 q_proj 和 v_proj
- 追求效果：包括所有注意力层和 MLP 层

为什么选择 q_proj 和 v_proj？
- 这两个层对模型输出影响最大
- 修改这两个层通常就能达到不错的效果
- 参数数量适中，训练效率高

```
Transformer 模型中的关键模块：
- q_proj: Query 投影层（查询投影）
- k_proj: Key 投影层（键投影）
- v_proj: Value 投影层（值投影）
- o_proj: Output 投影层（输出投影）

常见配置：
- ["q_proj", "v_proj"]: 只修改 Q 和 V（当前配置，参数少）
- ["q_proj", "k_proj", "v_proj", "o_proj"]: 修改所有注意力层（参数多，效果可能更好）
- ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]: 包括 MLP 层
```



3）Lora模型训练结束，保存文件

LoRA微调后的模型会生成 adapter_config.json 和 adapter_model.safetensors，仅包含低秩矩阵及缩放系数等增量参数。

![目录](./readme_img/目录.png)

保存的文件结构：

Qwen1.5-1.8B-Chat-LoRA/

├── adapter_model.safetensors          # LoRA 权重（主要文件）

├── adapter_config.json        # LoRA 配置

├── tokenizer.json                  # 分词器文件

├── tokenizer_config.json      # 分词器配置

├── config.json                        # 模型配置

└── ...                                   # 其他分词器相关文件

![lora-model](./readme_img/lora-model.png)

如何使用训练好的模型？

1. 加载原始模型：model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen1.5-1.8B-Chat')

2. 加载 LoRA 权重：model = PeftModel.from_pretrained(model, 'Qwen1.5-1.8B-Chat-LoRA')

3. 进行推理：使用加载的模型生成文本

参考文件：2_finetune_qwen_infer.py 展示了如何使用训练好的模型



##### 3）超参数

尽可能多的利用到GPU资源

当**先使用量化**再进行微调的时候：

```python
per_device_train_batch_size=16,  # 每个设备上的训练批次大小
gradient_accumulation_steps=2,  # 梯度累积步数，在进行反向传播前累积多少步
```

下图分别是取：

- **GPU**：RTX 4090(**24GB**) * 1

- **CPU**：**16** vCPU Intel(R) Xeon(R) Gold 6430

| per_device_train_batch_size | gradient_accumulation_steps | GPU使用率 |
| --------------------------- | --------------------------- | --------- |
| 4                           | 8                           | 50%-70%   |
| 1                           | 32                          | 20%-30%   |
| 8                           | 8                           | 70%-90%   |
| 16                          | 32                          | 90%-100%  |

![GPU](./readme_img/GPU2.png)

当**不使用量化**进行微调的时候：

```python
per_device_train_batch_size=4,  # 每个设备上的训练批次大小
gradient_accumulation_steps=8,  # 梯度累积步数，在进行反向传播前累积多少步
```

| per_device_train_batch_size | gradient_accumulation_steps | GPU使用率                                                 | 显存使用大小 |
| --------------------------- | --------------------------- | --------------------------------------------------------- | ------------ |
| 4                           | 8                           | 80%-100%                                                  | 12G          |
| 8                           | 4                           | 90%-100%                                                  | 17G          |
| 16                          | 2                           | 运行报错：torch.OutOfMemoryError 提示的 CUDA 内存不足问题 |              |

![GPU3](./readme_img/GPU3.png)



#### 2. lora进行推理

使用PEFT微调后，推理时需**同时加载「原始预训练模型」和「适配器参数」**，通过PEFT库提供的接口将两者动态合并（无需手动操作权重）。

##### 1）**关键步骤**

- **加载lora模型**，自动获取基模型的配置
- **加载预训练模型**（基模型）和分词器
- 将lora模型**注入**基模型中
- 正常进行**模型推理**

##### 2）注意事项

lora模型进行注入基模型（量化与否都可以）

![lora微调后的效果](./readme_img/lora微调后的效果.png)

#### 3. 量化

##### 1）什么是量化？

量化是用较低的数值精度（如 int8、int4）去表示原本的浮点数（float32），从而减小模型体积。

量化可以在**模型训练完成后**进行（Post-training Quantization，PTQ），也可以在**训练过程中**同步进行（Quantization-aware training，QAT）。

量化是在加载模型时通过 BitsAndBytesConfig 实现的。作用是使用 bitsandbytes 库将模型的权重加载为 4 位精度（int4）的格式。4 位量化可以显著减少模型的内存占用，同时在一定程度上保持模型的性能。

bitsandbytes 是一个优化库，主要用于加速和优化大规模机器学习模型的训练和推理，在资源受限的环境下进行深度学习任务。 bitsandbytes 支持多种低精度格式（如 int8、int4），以显著减少模型的内存占用和计算需求。

##### 2）QLoRA

**QLoRA**（Quantized Low-Rank Adaptation）是在LoRA基础上结合**4位量化技术**的高效微调方法，通过将预训练模型权重量化为低精度格式（如4-bit NF4），在大幅降低显存占用的同时保持与16位微调相当的性能。其核心价值在于让普通GPU（如消费级显卡）也能微调超大模型（如65B参数模型），是资源受限场景下大模型定制化的关键技术。

**核心原理：量化+低秩分解的双重优化**

继承LoRA的核心思想，在量化后的模型中插入低秩矩阵 A（维度 d×r）和 B（维度 r×k），仅训练这两个小矩阵的参数，原始权重全程冻结。最终模型输出为： 

![qlora1](./readme_img/qlora1.png)

其中 r≪min⁡(d,k)（通常 r=8∼32），参数量仅为全量微调的0.1%~1%。

```
# ============================================================================
# 量化模型使用说明
# ============================================================================
# 量化后的模型使用方式与普通模型相同
# 但需要注意以下几点：
# 
# 1. 显存占用：
#    - 量化后参数显存减少约 75%
#    - 但前向传播仍需要计算显存
#    - 总显存 = 量化参数显存 + 计算显存
# 
# 2. 性能影响：
#    - 推理速度：可能提升（取决于硬件）
#    - 模型效果：几乎不变（精度损失很小）
# 
# 3. 训练限制：
#    - 量化主要用于推理
#    - 训练时使用量化可能不稳定
#    - 如果训练，建议只量化部分层或使用 LoRA
# 
# 4. 兼容性：
#    - 需要安装 bitsandbytes 库
#    - 某些操作可能不支持量化
#    - 如果遇到问题，可以尝试不使用量化
# 
# 5. 与 LoRA 配合：
#    - 量化 + LoRA 是很好的组合
#    - 量化减少基础模型显存
#    - LoRA 只训练少量参数
#    - 两者结合可以在很小的 GPU 上训练大模型
# ============================================================================
```



#### 参与贡献

1.  Fork 本仓库
2.  新建 Feat_xxx 分支
3.  提交代码
4.  新建 Pull Request




#### 额外说明

1.  使用 Readme\_XXX.md 来支持不同的语言，例如 Readme\_en.md, Readme\_zh.md
2.  Gitee 官方博客 [blog.gitee.com](https://blog.gitee.com)
3.  你可以 [https://gitee.com/explore](https://gitee.com/explore) 这个地址来了解 Gitee 上的优秀开源项目
4.  [GVP](https://gitee.com/gvp) 全称是 Gitee 最有价值开源项目，是综合评定出的优秀开源项目
5.  Gitee 官方提供的使用手册 [https://gitee.com/help](https://gitee.com/help)
6.  Gitee 封面人物是一档用来展示 Gitee 会员风采的栏目 [https://gitee.com/gitee-stars/](https://gitee.com/gitee-stars/)
