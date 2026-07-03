# Nanotron 学习大纲

> **目标**: 系统掌握 nanotron —— HuggingFace 分布式预训练框架（3D 并行 + ZeRO-1 + FP8）
> **前置要求**: 熟悉 PyTorch、基础的分布式训练概念（DDP/FSDP）
> **总预估时间**: 40-60 小时

---

## 第一阶段：筑基（4-6 小时）

### 1.1 背景与定位
- **目标**: 理解 nanotron 解决什么问题、与 HF Transformers / Megatron-LM / DeepSpeed 的关系
- **阅读**:
  - `README.md` — 项目概述、安装、快速开始
  - `docs/your-first-training.md` — 第一次训练流程
  - `docs/3d_parallelism.md` — 3D 并行概念 Q&A
- **理解要点**:
  - 什么是 3D 并行（TP + PP + DP）以及各自解决的问题
  - ZeRO-1 与 ZeRO-2/3 的区别
  - nanotron vs Megatron-LM 的设计哲学差异

### 1.2 项目结构总览
- **目标**: 建立代码地图，知道每个模块在哪
- **阅读**: `AGENTS.md`（项目根目录）
- **动手**:
  ```bash
  # 浏览项目结构
  tree src/nanotron/ -L 2
  # 查看入口点
  head -30 run_train.py run_generate.py run_evals.py
  ```
- **理解要点**:
  - src layout 结构、106 个 Python 文件分布
  - 5 个 CLI 入口点各自的职责
  - 模块间依赖关系（trainer 是上帝类，依赖所有模块）

### 1.3 运行环境
- **目标**: 搭建可运行的环境，执行一次训练
- **阅读**: `AGENTS.md` → COMMANDS 章节
- **动手**:
  ```bash
  uv venv nanotron --python 3.11 && source nanotron/bin/activate
  uv pip install torch --index-url https://download.pytorch.org/whl/cu124
  uv pip install -e ".[dev,test]"
  pre-commit install
  ```
- **理解要点**:
  - torch>=1.13.1 兼容性说明
  - CUDA_DEVICE_MAX_CONNECTIONS=1 对 TP 的必要性

---

## 第二阶段：配置系统（2-3 小时）

### 2.1 Config 类层次结构
- **目标**: 理解 YAML → Python 对象的完整路径
- **阅读**: `src/nanotron/config/AGENTS.md` — 完整 API 文档
- **核心文件**:
  - `config.py:Config` — 根配置（700 行，14 个子配置）
  - `config.py:get_config_from_file()` — YAML 反序列化入口
  - `parallelism_config.py:ParallelismArgs` — 并行度配置
  - `models_config.py:LlamaConfig/Qwen2Config/Starcoder2Config` — 模型架构配置
- **理解要点**:
  - `@dataclass` + `__post_init__` 验证模式
  - `dacite` 类型转换管道（torch.dtype / PipelineEngine / enum）
  - 布尔鉴别器字段（is_llama_config / is_qwen2_config）的作用

### 2.2 配置实战
- **动手**:
  ```bash
  # 查看配置模板
  cat examples/config_tiny_llama.yaml
  # 阅读 Config.__post_init__ 理解验证逻辑
  less src/nanotron/config/config.py
  ```
- **练习**:
  - 尝试修改配置并观察 `get_config_from_file()` 的输出
  - 理解 `consumed_train_samples` 在恢复训练中的角色

---

## 第三阶段：并行基础设施（8-10 小时）

### 3.1 ParallelContext —— 分布式脊梁（2 小时）
- **目标**: 理解进程组管理和 5D 并行网格
- **阅读**: `src/nanotron/parallel/AGENTS.md`
- **核心文件**:
  - `parallel/context.py:ParallelContext` — 创建所有进程组
- **理解要点**:
  - 8 个进程组：`world_pg`, `tp_pg`, `cp_pg`, `dp_pg`, `pp_pg`, `ep_pg`, `dp_cp_pg`, `local_pg`
  - TP（节点内）+ PP（跨节点）+ DP（数据分片）网格
  - 5D 并行的含义：TP + PP + DP + CP + EP
- **动手**:
  ```python
  from nanotron.parallel import ParallelContext
  pctx = ParallelContext(tensor_parallel_size=2, pipeline_parallel_size=2, data_parallel_size=2)
  print(f"TP group: {pctx.tp_pg}")
  print(f"My ranks: tp={pctx.tp_rank}, pp={pctx.pp_rank}, dp={pctx.dp_rank}")
  ```

### 3.2 Tensor Parallel（TP，2 小时）
- **目标**: 理解张量并行分片机制
- **阅读**: `src/nanotron/parallel/tensor_parallel/AGENTS.md`
- **核心文件**:
  - `tensor_parallel/nn.py:TensorParallelColumnLinear` / `TensorParallelRowLinear`
  - `parameters.py:NanotronParameter`
- **理解要点**:
  - ColumnLinear: 输入全量 → 输出分片（沿特征维切分权重）
  - RowLinear: 输入分片 → 输出全量（沿特征维切分权重）
  - **传递全维度**（不要传分片后的维度）—— 内部自动分片
  - `assert CUDA_DEVICE_MAX_CONNECTIONS=1` 的原因
- **动手**:
  - 阅读 `test_tensor_parallel.py` 了解 TP 测试模式
  - 对比 ColumnLinear 和 RowLinear 的前向传播

### 3.3 Pipeline Parallel（PP，3 小时）
- **目标**: 理解流水线并行调度和 TensorPointer
- **阅读**: `src/nanotron/parallel/pipeline_parallel/AGENTS.md`
- **核心文件**:
  - `pipeline_parallel/block.py:PipelineBlock` — PP 构建块
  - `pipeline_parallel/tensor_pointer.py:TensorPointer` — 跨 PP 张量引用
  - `pipeline_parallel/engine.py` — AFAB / 1F1B 调度
  - `pipeline_parallel/functional.py` — 自动求导 hack（返回虚拟 CPU 张量）
- **理解要点**:
  - `PipelineBlock(module, pp_rank)` 将模块分配到特定 PP rank
  - AFAB（All-Forward-All-Backward）vs 1F1B（One-Forward-One-Backward）
  - TensorPointer：轻量引用（形状 + dtype + 设备 + rank + 组）
  - HACK：`functional.py` 返回 CPU 虚拟张量以触发 backward
- **动手**:
  - 阅读 `test_pipeline_parallel.py` 的 two-function 模式
  - 跟踪 TensorPointer 的创建和解析过程

### 3.4 Data Parallel（DP，1 小时）
- **目标**: 理解数据并行和 ZeRO-1 集成
- **阅读**: `src/nanotron/parallel/data_parallel/`（1 个文件）
- **理解要点**:
  - DDP 与 ZeRO-1 的交互
  - `tie_parameters()` 跨 DP rank 的权重同步

---

## 第四阶段：模型架构（6-8 小时）

### 4.1 NanotronModel 基类（1 小时）
- **目标**: 理解所有模型的抽象基类
- **阅读**: `src/nanotron/models/AGENTS.md`
- **核心文件**: `models/base.py:NanotronModel`
- **理解要点**:
  - 参数设置、PP block 排序、前向传播接口
  - `named_modules_in_pp_rank` —— 只在当前 PP rank 的模块

### 4.2 Llama 架构（2 小时）
- **目标**: 理解完整的 Llama 实现
- **阅读**: `src/nanotron/models/llama.py`
- **核心文件**: `models/llama.py:LlamaModel` / `LlamaForTraining`
- **理解要点**:
  - Transformer 块结构与 PipelineBlock 包装
  - QKV 合并投影（qkv_proj）vs 分离投影
  - RoPE 旋转位置编码（GPT-J interleaved 风格）
  - 损失计算（cross_entropy 跨 PP rank）

### 4.3 神经网络组件（2 小时）
- **目标**: 理解底层计算原语
- **阅读**: `src/nanotron/nn/AGENTS.md`
- **核心文件**:
  - `nn/attention.py` — 注意力后端注册表（flash, flex, sdpa, ring）
  - `nn/rotary.py` — RoPE / FlashRotaryEmbedding
  - `nn/layer_norm.py` — TritonLayerNorm / TritonRMSNorm
  - `nn/activations.py` — 激活函数注册表
  - `nn/moe.py` — MoE 路由和分组 GEMM
- **理解要点**:
  - `ALL_ATTENTION_FUNCTIONS` 字典：6 个注意力后端的可插拔设计
  - 纯计算 —— 无 ParallelContext、无分布式状态
  - Ring attention 用于上下文并行（长序列）

### 4.4 MoE 架构（1 小时）
- **阅读**: `examples/moe/AGENTS.md`
- **理解要点**:
  - dMoE（dense + MoE）设计
  - Expert Parallel 与 Token 路由
  - 辅助损失（aux_loss, z_loss）

### 4.5 权重转换（1 小时）
- **阅读**: `examples/llama/AGENTS.md`
- **核心文件**: `examples/llama/convert_hf_to_nanotron.py`
- **理解要点**:
  - HF ↔ nanotron 的 qkv 合并/分离
  - 旋转位置编码的 interleave ↔ half-split 转换
  - TP 分片权重的合并与重分片

---

## 第五阶段：训练循环（8-10 小时）

### 5.1 DistributedTrainer —— 上帝类（3 小时）
- **目标**: 理解训练主循环
- **阅读**: `src/nanotron/trainer.py`（1414 行）
- **核心方法**:
  - `__init__` — 初始化所有组件
  - `train()` — 主训练循环
  - `train_step()` / `train_step_inner()` — 单步训练
  - PP 前向/后向调度
- **理解要点**:
  - trainer 是**上帝类**：依赖所有模块（29 个 import）
  - 训练循环：数据加载 → PP 前向 → PP 后向 → 梯度累积 → 优化器 step
  - 恢复训练：consumed_train_samples + SkipBatchSampler

### 5.2 数据加载（2 小时）
- **阅读**: `src/nanotron/data/AGENTS.md`
- **核心文件**:
  - `dataloader.py:get_train_dataloader()` — 构建 DataLoader
  - `clm_collator.py:DataCollatorForCLM` — PP 感知的 collator
  - `nanoset.py:Nanoset` — 内存映射数据集
  - `samplers.py:SkipBatchSampler` — 恢复采样器
- **理解要点**:
  - PP 感知的批处理：非 I/O PP rank 收到 TensorPointer
  - SkipBatchSampler 如何实现精确恢复
  - Nanoset（datatrove 内存映射）vs NeMo（C++ 索引数据集）

### 5.3 优化器栈（3 小时）
- **阅读**: `src/nanotron/optim/AGENTS.md`
- **核心文件**:
  - `zero.py:ZeroDistributedOptimizer` — ZeRO-1
  - `gradient_accumulator.py:FP32GradientAccumulator` — FP32 梯度累积
  - `optimizer_from_gradient_accumulator.py` — 桥接模式
  - `clip_grads.py:clip_grad_norm` — 分布式梯度裁剪
- **理解要点**:
  - 层次结构：BaseOptimizer → InheritFromOtherOptimizer → OptimizerFromGradientAccumulator → ZeroDistributedOptimizer
  - 梯度流：backward → FP32 累积 → all-reduce → optimizer step → FP32→FP16 拷贝
  - ZeRO-1 仅分片优化器状态（动量、方差），不分片梯度或参数
  - SlicedFlatTensor：`_make_wrapper_subclass` 实现分片视图
- **动手**:
  - 阅读 test_zero.py 了解完整的 ZeRO-1 测试流程
  - 理解 no_sync 上下文对梯度累积的影响

---

## 第六阶段：序列化与检查点（2-3 小时）

### 6.1 检查点格式
- **阅读**: `src/nanotron/serialize/AGENTS.md`
- **核心文件**: `main.py:save()` / `weights.py:save_weights()` / `optimizer.py:save_optimizer()`
- **理解要点**:
  - "一个张量 = 一个 .safetensors 文件" 设计原则
  - 拓扑无关：存储每个张量的切片信息 → 加载时重建 + 重新分片
  - ZeRO-0 vs ZeRO-1 的不同保存策略
  - 优化器用 `.pt` 格式，权重用 `.safetensors` 格式
  - 跨 TP/PP 网格变化的加载逻辑

### 6.2 S3 集成
- **阅读**: `src/nanotron/s3_checkpoints/AGENTS.md`
- **理解要点**: s5cmd 后台上传/下载、分布式协调

---

## 第七阶段：推理与评估（2-3 小时）

### 7.1 生成/推理
- **阅读**: `src/nanotron/generation/AGENTS.md`
- **核心文件**: `decode.py:decode_text()` / `decode_tokenized()`
- **理解要点**:
  - PP 感知的解码循环
  - TP 分布式采样（all-to-all 通信）
  - Store 机制避免跨 PP 阶段冗余 KV-cache 通信
  - 14 个 TODO（@thomasw21）：无停止条件、P2P 访问脆弱、无 KV-cache 支持

### 7.2 评估
- **阅读**: `src/nanotron/eval/AGENTS.md`
- **理解要点**:
  - LightEval 封装器、Slurm 脚本生成
  - 8 个自定义评估任务族

---

## 第八阶段：高级主题（4-6 小时）

### 8.1 µTransfer 缩放
- **阅读**: `src/nanotron/scaling/AGENTS.md`
- **核心文件**: `scaling/parametrization.py`
- **理解要点**:
  - Spectral µTransfer（Greg Yang et al.）
  - TP 感知的扇入/扇出调整
  - `use_mup: true` 一行启用

### 8.2 FP8（实验性）
- **阅读**: `src/nanotron/fp8/AGENTS.md`
- **理解要点**:
  - FP8Tensor / FP8Linear / FP8Parameter
  - Transformer Engine 依赖、int8/uint8 存储
  - 实验性状态（15 个 TODO）、无分布式支持

### 8.3 日志和性能分析
- **阅读**: `src/nanotron/logging/AGENTS.md`
- **核心文件**: `logging/base.py:log_rank()` / `logging/timers.py:Timers`
- **理解要点**:
  - `log_rank()` 作为标准分布式日志器
  - CUDA 事件计时器单例
  - 45 个遗留下来的 `print()` 违规

---

## 第九阶段：测试（4-5 小时）

### 9.1 测试基础设施
- **阅读**: `tests/AGENTS.md` + `tests/helpers/AGENTS.md`
- **理解要点**:
  - Two-function 分布式测试模式
  - `init_distributed(tp,dp,pp)` + mp.spawn
  - 8 个 helper 模块（无 conftest.py、无 mock）
  - 参考模型对比正确性验证

### 9.2 测试实战
- **动手**:
  ```bash
  # 运行测试
  make test
  # 理解分布式测试模式
  less tests/test_distributed.py
  less tests/test_pipeline_parallel.py
  ```
- **练习**: 编写一个简单的分布式测试

### 9.3 CI 与质量
- **阅读**: `.github/workflows/` 中的 CI 配置
- **理解要点**:
  - `code_quality.yaml` 只运行 cloc
  - 两个 GPU 测试工作流（T4 / A10G）
  - Lint 仅本地运行（pre-commit）

---

## 学习路径图

```
第一阶段：筑基 ─────────────────────────────────────┐
      ↓                                              │
第二阶段：配置系统 ─────────────────────────────────┤
      ↓                                              │
第三阶段：并行基础设施 ─────────────────────────────┼──→ 第九阶段：测试（贯穿）
      ↓                                              │
第四阶段：模型架构 ─────────────────────────────────┤
      ↓                                              │
第五阶段：训练循环 ───── 核心目标 ──────────────────┘
      ↓
第六阶段：序列化
      ↓
第七阶段：推理与评估
      ↓
第八阶段：高级主题（FP8 / µTransfer / Logging）
```

### 推荐的渐进路径

| 阶段 | 核心目标 | 时间 | 产出 |
|------|----------|------|------|
| 1-2 | 理解项目定位和配置系统 | 6-9h | 能读懂 YAML 配置 |
| 3 | 理解 3D 并行机制 | 8-10h | 能解释 TP/PP/DP 交互 |
| 4 | 理解模型构建 | 6-8h | 能读懂 Llama 实现 |
| 5 | 理解训练循环 | 8-10h | 核心技能 |
| 6-8 | 周边系统 | 8-12h | 覆盖面 |
| 9 | 测试与质量 | 4-5h | 验证能力 |

---

## 关键公约与反模式速查

### 公约
| 公约 | 描述 |
|------|------|
| `log_rank()` 而非 `print()` | 分布式感知日志 |
| `from nanotron import distributed as dist` | 禁止直接调 `torch.distributed` |
| TP 线性层传**全维度** | 内部分片，不传分片维度 |
| PipelineBlock 包装跨 PP 模块 | 不使用裸 `nn.Module` |
| `@dataclass` + `__post_init__` | 配置类模式 |
| Tensor shape 注释 | 注意力/模型代码必须标注 `# [batch, seq, hidden]` |

### 反模式
| 反模式 | 位置 |
|--------|------|
| `print()` 替代 `log_rank()` | ~45 处（config.py 最严重） |
| `fsspec` 的 `mode` 参数 | s3_checkpoints/fsspec.py |
| 裸 `except:` | ring_attention_lucidrain.py:729 |
| 分片维度传给 TP 线性层 | 新人常见错误 |
| 大量小张量跨 PP 传输 | 性能杀手 |

---

## 参考命令

```bash
# 训练
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 run_train.py \
  --config-file examples/config_tiny_llama.yaml

# 推理
torchrun --nproc_per_node=1 run_generate.py \
  --ckpt-path checkpoints/{N}/ --tp 1 --pp 1

# 测试
make test
pytest tests/test_distributed.py -x -v
pytest -m fa2 tests/kernels/
pytest -n 12 tests/

# Lint
pre-commit run --all-files
```
