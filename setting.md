# JUICE 本地模型路径与加载验证

本文记录当前机器 `juice` conda 环境中可用的本地模型路径，以及模型加载验证结果。

## 1. Conda 环境

```bash
conda activate juice
```

验证版本：

```text
Python 3.11.17
torch 2.5.1+cu124
transformers 5.13.1
```

## 2. 本地模型路径

| 用途 | 本地路径 | 状态 |
|---|---|---|
| Flan-T5-Small | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small` | 可加载 |
| SigLIP2 encoder | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224` | 可加载 |
| SigLIP2 decoder | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder` | 可加载 |
| JUICE-2B-SigLIP2 | `/horizon-bucket/robot_lab/users/yaoting.huang-labs/JUICE-2B-SigLIP2` | 当前不完整 |

## 3. 环境变量

`juice/representations.py` 支持以下环境变量覆盖模型路径：

```bash
export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
export JUICE_SIGLIP2_DECODER_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder
```

未设置这些变量时，代码仍按原 JUICE 逻辑从 Hugging Face Hub 加载。

## 4. 加载验证结果

### 4.1 Flan-T5-Small

验证命令：

```bash
conda run -n juice python -c "import os; os.environ['JUICE_T5_DIR']='/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small'; from juice.representations import T5TextEncoder; enc=T5TextEncoder(); print(type(enc.model).__name__, sum(p.numel() for p in enc.model.parameters()))"
```

结果：

```text
T5EncoderModel
35332800
```

结论：可加载。加载时会出现 `lm_head.weight UNEXPECTED` 提示，这是因为用
`T5EncoderModel` 加载完整 T5 模型，属于预期现象，不影响 JUICE 使用。

### 4.2 SigLIP2 Encoder

验证命令：

```bash
conda run -n juice python -c "import os; os.environ['JUICE_SIGLIP2_DIR']='/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224'; from juice.representations import build_image_encoder; enc=build_image_encoder('siglip2'); print(type(enc).__name__, sum(p.numel() for p in enc.vision.parameters()))"
```

结果：

```text
SigLIP2Encoder
427680704
```

输出 shape 验证：

```text
[1, 256, 1152]
```

结论：可加载。加载时可能有 `bos_token_id` / `eos_token_id` 超出 vocab 的提示，
但模型权重加载成功，特征输出 shape 正确。

### 4.3 SigLIP2 Decoder

验证命令：

```bash
conda run -n juice python -c "import os; os.environ['JUICE_SIGLIP2_DECODER_DIR']='/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder'; from juice.representations import build_image_decoder; dec=build_image_decoder('siglip2'); print(type(dec).__name__, sum(p.numel() for p in dec.parameters()))"
```

结果：

```text
RAEDecoder
415587532
```

结论：可加载。

### 4.4 JUICE-2B-SigLIP2

当前目录：

```text
/horizon-bucket/robot_lab/users/yaoting.huang-labs/JUICE-2B-SigLIP2
```

只包含：

```text
text_head/config.json
text_head/model.safetensors
```

缺少：

```text
config.json
model.safetensors
```

因此当前不能加载完整 JUICE 推理模型。从零训练 Base 暂时不需要该模型；后续如果要
`init_from` 或做推理，需要先补全：

```bash
hf download CedLJH/JUICE-2B-SigLIP2 \
    --local-dir /horizon-bucket/robot_lab/users/yaoting.huang-labs/JUICE-2B-SigLIP2
```

## 5. Base 训练使用方式

从零训练两模态 Base 只需要 SigLIP2 encoder、SigLIP2 decoder 和 Flan-T5-Small。
推荐在启动前设置：

```bash
conda activate juice

export JUICE_T5_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/flan-t5-small
export JUICE_SIGLIP2_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2-so400m-patch14-224
export JUICE_SIGLIP2_DECODER_DIR=/horizon-bucket/robot_lab/users/yaoting.huang-labs/siglip2_decoder
```

训练入口仍使用：

```bash
python -m scripts.train.train --config configs/base/base_vl.yaml
```
