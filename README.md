# MiMo-V2.6-Distill-Qwen-9B 在  BW1000 + SGLang 0.5.10rc0

> **超算互联网 × 光合开发者社区“国芯国模”黑客松（2026 Q4 赛季） · T01 技术报告**
> 
> 模型：`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` · 卡型：`BW1000 × 1` · 推理精度：`BF16` · 框架：`SGLang（DTK 定制构建）`
> 
| 指标 | 提升幅度 | 备注 |
| ---- | ---- | ---- |
| 输出吞吐 | **+12.70%** |  
| 平均 TTFT | **+2.86%** | 
| 平均 TPOT | **+10.74%** | 

## 1. 简介

本文档记录 `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` 在 `BW1000 + SGLang 0.5.10rc0（DAS/DTK 26.04 构建）`、`BF16` 环境中的适配、启动、Smoke、精度和性能测试结果。

模型为约 **9B 参数**的 MiMo-V2.6 蒸馏模型，基于 Qwen3.5 系列架构。`server.log` 中实际加载的类为 `Qwen3_5ForConditionalGeneration`，使用混合 GDN / 线性注意力。**本报告只验证文本推理**，未提交图像或其他多模态负载测量。

**适配核心差异：** 使用超算互联网 BW1000 / DTK 26.04 定制 SGLang 环境；设置 `ROCBLAS_TENSILE_LIBPATH`，让 rocBLAS/Tensile 加载针对 C64 工作负载独立寻优的计算库。服务选择 `triton` attention backend、`TP=1`、上下文 `20480`、`MEM_FRAC=0.90`、最大运行请求 `64`。本方案不以改变权重、模型结构、tokenizer 或采样语义规避计算。

相关获取地址：

- **比赛模型（T01，超算互联网 AI 社区）：** [MiMo-V2.6-Distill-Qwen-9B](https://www.scnet.cn/ui/aihub/models/sugon_scnet/MiMo-V2.6-Distill-Qwen-9B)；
- **模型原始说明：** [XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)。
- **开发镜像：** `image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10`。
- **GitLab 提交仓库：** [mimo-v2.6-distill-qwen-9b_dcu_bw1000](https://developer.sourcefind.cn/codes/mgpyqo6belfx/mimo-v2.6-distill-qwen-9b_dcu_bw1000)；SSH：`ssh://git@developer.sourcefind.cn:2222/mgpyqo6belfx/mimo-v2.6-distill-qwen-9b_dcu_bw1000.git`。

参考文档：

- [MiMo 模型卡及公开部署说明](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/blob/main/README.md)
- 仓库中的 `run.sh`、`smoke.sh`、`verify.py`、`bench.sh`

仓库内容：

| 文件 | 作用 | 产出或记录 |
| --- | --- | --- |
| `env.sh` | 模型、镜像、框架、卡型、并行方式及运行参数 | 所有脚本读取的配置 |
| `env_check.sh` | 采集实际环境和关键哈希 | `env.log` |
| `requirements-extra.txt`（如存在） | 在镜像基础上安装额外依赖 | 安装记录见 `run.sh` / `server.log` |
| `patches/` | C64 计算库及可能存在的源码补丁 | `library_gpu5/`、校验文件 |
| `run.sh` | 检查依赖/优化库、启动 SGLang、轮询 `/health` | `server.log` |
| `smoke.sh` | 健康、模型列表、单轮、多轮、流式问答 | `smoke.log` |
| `verify.py` | 精度评测；默认公开参考模式，`--official` 为官方基线模式 | `verify_result.json`、`verify_runs/` |
| `data/`、`baselines/` | 评测子集和参考文件 | JSONL / JSON |
| `bench.sh` | 4096/16384 输入 × C1/C8/C64 × 2 轮 | `bench/round1.jsonl`、`bench/round2.jsonl`、`bench/summary.md`、逐档日志 |
| `.gitattributes` | 指定 `.dat/.co/.hsaco` 等二进制由 Git LFS 管理 | LFS 指针与对象 |
| `platform/` | 超算互联网平台证明 | Notebook、资源配置、模型管理等截图（按实有材料补齐） |

**一键复现**（须在相同或兼容的 BW1000 + DTK 26.04 环境运行，并先获取模型权重与 tokenizer）：

```bash
git lfs install
# 文件有点大，包含了优化库的相关参数，900多MB，可以分段下载
git clone ssh://git@developer.sourcefind.cn:2222/mgpyqo6belfx/mimo-v2.6-distill-qwen-9b_dcu_bw1000.git
cd mimo-v2.6-distill-qwen-9b_dcu_bw1000
git lfs pull

# 应先确认 env.sh 的 MODEL_PATH、镜像引用和 C64 库文件；
# 当前已留存的 env.sh 中 IMAGE_NAME 仍为历史占位值，详见第 2/8 节。
bash run.sh
bash env_check.sh
bash smoke.sh
python3 verify.py --selfcheck

# 以下为当前 NVIDIA/B300 公开参考模式，非官方竞赛精度验收。
source env.sh && python3 -u verify.py --workers 4

# 六档文本负载，每档两轮；仅第二轮计入本报告性能数据。
bash bench.sh
```

`run.sh` 在端口已被占用时**会报错停止**，不是静默复用原服务。重新运行前须检查 30000 端口上的旧服务及其使用的优化库；不应并行启动两个性能测试。

## 2. 验证环境

**开发镜像：** `image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10`（超算互联网社区镜像 tag 为 `v0.5.10`，与 Python 包实际版本 `0.5.10rc0+das...` 不是同一种版本标识）。

重点组件（由 `env.log` 采集的**运行时实际版本**；因基础镜像的安装前快照缺失，不臆测“镜像自带”或“升级前版本”）：

| 组件 | 版本 | 备注 |
| --- | --- | --- |
| DTK | `26.04` | `/opt/dtk/.info/rocm_version` |
| `torch` | `2.9.0+das.opt1.dtk2604.2605140906.gcbed15` | DTK 特定构建 |
| `triton` | `3.5.1+das.opt1.dtk2604.torch290.2605181637.gd4164b` | DTK 特定构建 |
| `sglang` | `0.5.10rc0+das.opt2.alpha.dtk2604.torch290.2605181752.g91be88` | 框架运行时版本 |
| `sglang-das` | 未发现独立版本号 | SGLang 本身已是 DAS/DTK 定制构建 |
| `transformers` | `5.3.0` | 运行时版本；是否由基础镜像升级待核对 |
| `tokenizers` | `0.22.2` | 运行时版本；是否由基础镜像升级待核对 |
| `aiter` | `0.1.2+das.opt1.dtk2604.torch290.2605181514.g398fc5` | 实际安装的算子依赖 |
| Python | `3.10.12` | 运行成功；日志另有推荐 Python 3.11 的提示 |

- **卡型与卡数：** BW1000 × 1（64 GB 显存），TP=1、EP=1、PP=1；`HIP_VISIBLE_DEVICES=0`。
- **模型路径：** `/MiMo-V2.6-Distill-Qwen-9B`；实际下载方式/快照哈希尚未提供。
- **服务监听：** `127.0.0.1:30000`；服务模型名 `mimo-v2.6-9b`。
- **操作系统：** Linux 5.15.0-25-generic，x86_64。

环境自检（`env.log` 关键部分**原文摘录**）：

```text
==== environment 2026-11-25T15:16:16+08:00 ====
MODEL_PATH=/MiMo-V2.6-Distill-Qwen-9B
SERVED_NAME=mimo-v2.6-9b
FRAMEWORK=sglang
IMAGE_NAME=FILL_OFFICIAL_IMAGE_REFERENCE
HARDWARE_TYPE=BW1000
TP=1 EP=1 PP=1
MAX_LEN=20480 MAX_RUNNING_REQUESTS=64
MEM_FRAC=0.90
CHUNKED_PREFILL_SIZE=not_explicitly_set
==== DTK ====
--- /opt/dtk/.info/rocm_version
26.04
Python: 3.10.12 (main, Mar  3 2026, 11:56:32) [GCC 11.4.0]
sglang==0.5.10rc0+das.opt2.alpha.dtk2604.torch290.2605181752.g91be88
torch==2.9.0+das.opt1.dtk2604.2605140906.gcbed15
triton==3.5.1+das.opt1.dtk2604.torch290.2605181637.gd4164b
transformers==5.3.0
tokenizers==0.22.2
aiter==0.1.2+das.opt1.dtk2604.torch290.2605181514.g398fc5
torch.version.hip 6.3.26113
torch.version.cuda None
```

这里的 `IMAGE_NAME=FILL_OFFICIAL_IMAGE_REFERENCE` 是**原始 `env.log` 采集时的真实内容**，不得篡改历史日志。平台镜像真实地址已在上文给出；提交前应将 `env.sh` 中的占位符修改为该地址，并在真实运行环境重采 `env.log`，记录新旧环境证据的对应关系。

**超算互联网平台（参赛算力）**：

| 项 | 值 |
| --- | --- |
| 平台 / 区域 | 超算互联网 SCNet · **华中一区【A区】** |
| 资源组 | **113组**，`hx1hgbwnormal` |
| Notebook 实例 | `2611232307137639`![img.png](img.png)（用户提供的实例列表截图；对应运行主机 ID `2124882466341396482`） |
| CPU 硬件型号描述 | `2 × 64C`（平台所列主机 CPU 规格，**非分配的 CPU 核数**） |
| Notebook 分配 CPU | **15 核** |
| Notebook 内存 | **59 GB** |
| 系统盘 | **50 GB** |
| 文件存储 | `/root/private_data` 为本次结果所在路径 |
| 加速卡与显存 | **BW1000 × 1；64 GB** |
| 开发镜像 | `sglang-0.5.10:v0.5.10`，完整拉取地址 `image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10` |
| 模型获取方式 | T01 模型地址 `https://www.scnet.cn/ui/aihub/models/sugon_scnet/MiMo-V2.6-Distill-Qwen-9B`；实际从模型库克隆或下载的命令**未记录在本证据包中** |
| 服务映射 | 后端 **`127.0.0.1:30000`** 已确认；|
| 平台证据 | `platform/` 应保留 Notebook 创建/配置、环境自检、模型管理和映射截图；已收到 Notebook 列表等部分截图，其余需在最终仓库核对![img_1.png](img_1.png) |

## 3. 适配优化方案

### 3.1 基础镜像

基于社区镜像：

```bash
docker pull image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10
```

选择该镜像是因为本次已在其中实测 **DTK 26.04、SGLang 0.5.10rc0 DAS、PyTorch 2.9.0 DAS**，可加载该模型并使用 BW1000 的 Triton 注意力实现。

### 3.2 软件包升级
无

### 3.3 代码改动与 C64 优化计算库

**本次实际可确认的主要改动**不是 `sglang` 源码中的手工 patch，而是在现有 `env.sh`、`run.sh` 中选择独立的 C64 rocBLAS/Tensile 优化库：

- **作用位置：** `env.sh` 中的 `ROCBLAS_TENSILE_LIBPATH` 和 `run.sh` 中的启动/校验逻辑；优化文件位于 `patches/rocblas_tuned_library_c64_17method/library_gpu5/`。
- **改了什么：** 矩阵乘法 Kernel 选择
- **为什么改：** 面向高并发与长上下文的 BF16 GEMM 工作负载选择更合适的 Kernel
- **精度影响：** 无影响

`env.sh` 中的真实库选择：

```bash
export ROCBLAS_TENSILE_LIBPATH="$SUBMISSION_ROOT/patches/rocblas_tuned_library_c64_17method/library_gpu5"
```

`env.log` 已记录当前库中的 **103 个 `.dat` 文件**，并采集以下两份核心文件 SHA256：

| 文件 | SHA256 |
| --- | --- |
| `GemmGenerality_AI.dat` | `222e8ef36e51d82c742598dec5d7218ba2e751602d8bc36ed596bd6deb56835c` |
| `GemmGeneralityAdd.dat` | `33c9ac503ca908f1595bde89ef98776c8df0ad19b6ed34e637dc85a13ed899e9` |


### 3.4 升级与部署步骤

在匹配基础镜像、且模型已下载至 `MODEL_PATH` 的环境中：

```bash
# ① 选择原始验证镜像（在超算互联网 Notebook 内也可直接选择该镜像）
docker pull image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10

# ② 进入仓库，按实际文件内容条件安装额外依赖
cd mimo-v2.6-distill-qwen-9b_dcu_bw1000
source env.sh
if [ -s requirements-extra.txt ]; then
    "$PYTHON_BIN" -m pip install --no-deps -r requirements-extra.txt
fi

# ③ 如存在源码补丁，run.sh 负责检查是否已应用并按名称顺序执行。
#    本次证据没有证明存在任何具体 *.patch，故不列虚构补丁。

# ④ 校验优化库（完整库通过 Git LFS 获取）
git lfs pull
test -s "$ROCBLAS_TENSILE_LIBPATH/GemmGenerality_AI.dat"
test -s "$ROCBLAS_TENSILE_LIBPATH/GemmGeneralityAdd.dat"
sha256sum "$ROCBLAS_TENSILE_LIBPATH/GemmGenerality_AI.dat" \
          "$ROCBLAS_TENSILE_LIBPATH/GemmGeneralityAdd.dat"

# ⑤ 启动模型与健康检查
bash run.sh
```

## 4. 服务启动脚本

`env.sh` 的关键启动配置如下。镜像一行写出**应更新的正式值**，原始日志仍保留原采集值：

```bash
export MODEL_PATH="/MiMo-V2.6-Distill-Qwen-9B"
export SERVED_NAME="mimo-v2.6-9b"
export IMAGE_NAME="image.scnet.cn:5000/aihub/dcu/aisearch_sudy/sglang-0.5.10:v0.5.10"
export FRAMEWORK="sglang"
export HARDWARE_TYPE="BW1000"
export HOST="127.0.0.1"
export PORT=30000
export TP=1
export EP=1
export PP=1
export MAX_LEN=20480
export MAX_RUNNING_REQUESTS=64
export MEM_FRAC=0.90
export HIP_VISIBLE_DEVICES=0
export CHUNKED_PREFILL_SIZE=""    # 不显式传 flag
export EXTRA_ARGS=""
export LOAD_TIMEOUT=1200
```

`run.sh` 另外设置了 `SGLANG_USE_LIGHTOP=1`、`SGLANG_KV_LAYOUT_DCU_FA=0`、`SGLANG_USE_AITER_FP8_ASM_MOE=1`、`SGLANG_USE_TRITON_EXTEND_FROM_AITER=1`、`SGLANG_ROCM_FUSED_DECODE_MLA=0`，以及 DTK 专用 `LD_LIBRARY_PATH`。

启动：

```bash
bash run.sh
```

`server.log` 首部 `COMMAND:` 的实际展开命令（2026-11-25）：

```bash
python3 -u -m sglang.launch_server \
  --model-path /MiMo-V2.6-Distill-Qwen-9B \
  --served-model-name mimo-v2.6-9b \
  --tp-size 1 \
  --context-length 20480 \
  --mem-fraction-static 0.90 \
  --max-running-requests 64 \
  --host 127.0.0.1 --port 30000 \
  --trust-remote-code \
  --attention-backend triton
```

重点参数：

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--tp-size`、EP、PP | `1 / 1 / 1` | 单机单卡，不使用多机并行 |
| `--context-length` | `20480` | 覆盖 16K 输入 + 1K 输出的压测 |
| `--mem-fraction-static` | `0.90` | 本次实测显存分配比例 |
| `--max-running-requests` | `64` | C64 测试的运行请求上限 |
| `--attention-backend` | `triton` | 实际启动参数 |
| `--chunked-prefill-size` | **未显式传入** | `server.log` 实际解析到 `8192`，由框架运行时决定 |
| `ROCBLAS_TENSILE_LIBPATH` | `patches/.../library_gpu5` | 使服务加载 C64 优化库 |
| `--reasoning-parser` | **未配置** | Smoke 实际输出的 `<think>` 在 `content` 内，`reasoning_content=null` |


## 5. Smoke 测试

执行：

```bash
bash smoke.sh
```

实际测试接口为 `http://127.0.0.1:30000`，`smoke.sh` 使用 `temperature=0`、`max_tokens=256`，覆盖健康、模型列表、单轮、多轮和 SSE 流式响应。

典型命令（与脚本所测接口一致）：

```bash
curl --noproxy '*' -sf http://127.0.0.1:30000/health \
  -o /dev/null -w 'HTTP %{http_code}\n'

curl --noproxy '*' -sf http://127.0.0.1:30000/v1/models

curl --noproxy '*' -sf http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mimo-v2.6-9b",
    "messages": [{"role": "user", "content": "用一句话介绍国产异构加速器。"}],
    "temperature": 0,
    "max_tokens": 256
  }'

# 多轮与 stream=true 的具体请求见 smoke.sh，原始输出见 smoke.log。
```

`smoke.log` 核验：

| 项目 | 实测结果 |
| --- | --- |
| `/health` | `HTTP 200` |
| `/v1/models` | 返回 `mimo-v2.6-9b`，`max_model_len=20480` |
| 单轮问答 | 最终回答：“国产异构加速器是指将CPU、GPU、NPU等不同架构的加速单元协同工作的国产加速产品，用于提升AI训练与推理等计算密集型任务的性能。” |
| 多轮问答 | 问“我叫什么名字？”；最终回答“你叫小海。” |
| 流式问答 | 收到 SSE `data:` 片段，并以 `data: [DONE]` 结束 |
| **总结果** | **`[smoke] PASS`** |

单轮原始响应同时含 `<think>...</think>` 内容，此处只引用最终回答片段，**不是对原始日志的删改**；完整响应始终保存在 `smoke.log`。

## 6. 精度测评

`verify.py` 支持 `--selfcheck`、默认 NVIDIA/B300 公开参考对照模式和 `--official` 官方基线模式。**本次实际完成的是默认公开参考模式**；`verify_result.json` 明确记录 `official_competition_baseline=false`、`official_verification_passed=null`、`passed=null`。

```bash
python3 verify.py --selfcheck
source env.sh && python3 -u verify.py --workers 4
```

脚本自检功能存在，但这份 12 文件证据包没有单独提供本次 `selfcheck` 的 stdout；如赛事要求应补交执行记录。

### 6.1 主提交精度结果（以 `verify_result.json` 为准）

下述主提交结果与第 6.2 节 A/B 图示对照使用**不同采样配置**，不得混为一组比赛评分。

实际评测配置（从 `verify_result.json` 获取，不使用模板中的示例值）：

| 数据集 | 子集题数 | max_tokens | 解码设置 | 思考开关 | 判分方式 |
| --- | ---: | ---: | --- | --- | --- |
| GSM8K | **1319** | **16384** | `temperature=0` | **开启**（`enable_thinking=true`） | 去除思考字段后，解析 `\boxed{}` / `Answer` / `####` 或严格末行数值，按数值比较 |
| MMLU | **1319** | **4096** | `temperature=0` | **开启**（`enable_thinking=true`） | 从最终答案文本提取 A–D，与正确选项比较 |

实际结果：

| 数据集 | 正确数 | 本次准确率 | 已解析 | 截断 | 未解析 | API 错误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | **1222 / 1319** | **92.6459%** | 1286 | 30 | 3 | 0 |
| MMLU | **1062 / 1319** | **80.5155%** | 1276 | 35 | 8 | 0 |

### 6.2 补充精度实验：优化前后 A/B 对照（独立图示记录）

以下数据摘录自额外提供的《推理端到端精度验证：GSM8K / MMLU 优化前后对照》图示，**并非上方 `verify_result.json` 对应的评测运行**。 图示证据可与本次报告一并归档为 [`evidence/accuracy_ab_comparison.png`](evidence/accuracy_ab_comparison.png)；请与本次报告一同提交图片。该图记载 A/B 使用相同模型权重和评测集，且 HTTP 错误率均为 0.00%；目前尚未提供 A/B 两组完整的逐题答案、生成请求、运行日志或模型/库校验值，因而这些数据仅作为**补充实验观察**，不能替换第 6.1 节的主提交成绩。

**Thinking ON：对照配置（图示记录）**

| 项目 | 本次 A/B 对照配置 |
| --- | --- |
| 模型 / 设备 / 精度 | MiMo-V2.6-Distill-Qwen-9B / BW DCU / BF16 |
| 并行 / 上下文 | TP=1 / Context=20480 |
| 样本量 | GSM8K 1319 题；MMLU 57 学科分层子集 1319 题 |
| 解码参数 | `temperature=0.6`、`top_p=0.95`、Thinking ON |
| GSM8K 输出上限 | `max_tokens=16384` |
| MMLU 输出上限 | `max_tokens=2048` |
| 组别 | A：未优化；B：优化（按图示标注） |

**Thinking ON：准确率与截断率对照**

| 数据集 | A 未优化准确率 | B 优化准确率 | 观测提升 | A 输出截断率 | B 输出截断率 | HTTP 错误率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K（1319 题） | **91.58%** | **92.95%** | **+1.37 pp** | 0.91% | 0.38% | 0.00% |
| MMLU（1319 题） | **81.05%** | **81.96%** | **+0.91 pp** | 6.14% | 5.84% | 0.00% |

上述两项为优化前后**观测到的差值**，不是官方评测评分提升的认定；截图中未提供可核验的精确正确题数，故不反推或编造 `correct / n`。

**Thinking OFF：固定抽样回归（图示记录）**

| 数据集 | 固定抽样题数 | A1 | B | A2 | 观察结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| GSM8K | 200 | 89.50% | 89.50% | 89.50% | 三阶段总准确率一致，差值 0.00 pp |
| MMLU | 570 | 75.09% | 75.09% | 75.09% | 三阶段总准确率一致，差值 0.00 pp |

此处的 **Thinking OFF** 是另一套较小的固定抽样回归实验，**不得与 Thinking ON 的 1319 题结果混算或相互代替**。

**NVIDIA/B300 外部参考（图示记录，仅供探索性比较）：**

| 平台 / 配置 | GSM8K 准确率 | 与 92.27% 外部参考的算术差值 |
| --- | ---: | ---: |
| NVIDIA B300 · AxiomML（外部公开参考） | 92.27% | — |
| BW DCU · A 未优化 | 91.58% | −0.69 pp |
| BW DCU · B 优化 | 92.95% | +0.68 pp |

> **可比性与证据边界：** 截图注明第三方参考的评测协议尚未完全核对；并且本 A/B 截图使用 `temperature=0.6`、`top_p=0.95`、MMLU `max_tokens=2048`，而主提交 `verify_result.json` 记录 `temperature=0`、`top_p=null`、MMLU `max_tokens=4096`。所以 **92.95% / 81.96% 不能替换主提交的 92.6459% / 80.5155%，也不能写入 `verify_result.json` 或官方 PASS 结论**。如需把 A/B 数字作为正式提交成绩，必须先提供对应原始 JSONL、完整运行配置和可追溯的环境/库版本，并按赛事要求重新生成独立验证结果。


### 6.3 官方 GPU 基线对照（赛事模板要求）

| 数据集 | 赛事官方 GPU 基线 | 本次提交 | 劣化（pt） | 允许容差 | 官方判定 |
| --- | --- | ---: | --- | --- | --- |
| GSM8K | **主办方基线文件未取得** | **92.6459%** | 无法计算 | 以 T01 任务池正式公示为准（模板示例 ≤2 pt） | **尚未判定** |
| MMLU | **主办方基线文件未取得** | **80.5155%** | 无法计算 | 以 T01 任务池正式公示为准（模板示例 ≤2 pt） | **尚未判定** |

GSM8K 的 **92.27%** 是 NVIDIA B300 第三方公开参考值，与本次主提交相差 **+0.3759 pp**。但 `verify_result.json` 记录 `same_subset_sha256_verified=false`、`official_competition_baseline=false`、`passed=null`，因此不能将该值写成官方基线或将官方验收标为 PASS；MMLU 没有经验证的 NVIDIA 公开参考值。





`verify_result.json` **原文**：

```json
{
  "MODEL_ID": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
  "CARD": "BW1000",
  "FRAMEWORK": "sglang",
  "PRECISION": "bf16",
  "verification_mode": "nvidia_public_reference_1319_each",
  "official_competition_baseline": false,
  "official_verification_passed": null,
  "passed": null,
  "completed": true,
  "reference_comparison_only": true,
  "reference_file": "baselines/XiaomiMiMo__MiMo-V2.6-Distill-Qwen-9B.public_reference.json",
  "baseline_file": "baselines/XiaomiMiMo__MiMo-V2.6-Distill-Qwen-9B.public_reference.json",
  "baseline_sha256": "1aea6ce2032e2cebc85730e50703c901640b44f1e6083ad31a640977d65a543f",
  "reference_accuracy_available": {
    "gsm8k": true,
    "mmlu": false
  },
  "reference_same_subset_verified_for_all": false,
  "run_dir": "verify_runs/nvidia_reference/20261125T073009Z_59650",
  "detail": {
    "gsm8k": {
      "n": 1319,
      "correct": 1222,
      "accuracy_percent": 92.64594389689158,
      "status_counts": {
        "parsed": 1286,
        "truncated": 30,
        "unparsed": 3
      },
      "api_errors": 0,
      "answers_jsonl": "verify_runs/nvidia_reference/20261125T073009Z_59650/gsm8k/answers.jsonl",
      "subset": "data/gsm8k_1319.jsonl",
      "subset_sha256": "bc9343d9ce2c1060cfd7022841cea650c2b1e2fc43f9ffda556343348478f8ab",
      "generation": {
        "temperature": 0,
        "top_p": null,
        "top_k": null,
        "max_tokens": 16384,
        "extra_body": {
          "chat_template_kwargs": {
            "enable_thinking": true
          }
        }
      },
      "reference_comparison": {
        "nvidia_reference_accuracy_percent": 92.27,
        "gap_pp": 0.3759,
        "within_2pp_reference": true,
        "same_subset_sha256_verified": false,
        "comparison_status": "exploratory_different_or_unknown_reference_subset"
      }
    },
    "mmlu": {
      "n": 1319,
      "correct": 1062,
      "accuracy_percent": 80.51554207733132,
      "status_counts": {
        "parsed": 1276,
        "truncated": 35,
        "unparsed": 8
      },
      "api_errors": 0,
      "answers_jsonl": "verify_runs/nvidia_reference/20261125T073009Z_59650/mmlu/answers.jsonl",
      "subset": "data/mmlu_1319.jsonl",
      "subset_sha256": "3518fb096b6f9c985df19d6217006963520ec4ed8be5de7c32984c2424546617",
      "generation": {
        "temperature": 0,
        "top_p": null,
        "top_k": null,
        "max_tokens": 4096,
        "extra_body": {
          "chat_template_kwargs": {
            "enable_thinking": true
          }
        }
      },
      "reference_comparison": null
    }
  },
  "evaluated_utc": "2026-11-25T09:13:43.442876+00:00",
  "warning": "NVIDIA/B300 third-party public reference comparison only; not an organizer-issued official baseline or an official PASS. Different subset, prompts or generation settings may not be directly comparable."
}
```

**精度结论：** 已完成两个数据集各 1319 题的本地精度测量，API 错误均为 0；**官方基线验收尚未执行，不能将 `passed: null` 修改为 `true`**。获得组委会指定 Baseline 和子集后，按其规则使用 `python3 verify.py --official` 重新评测，原始第三方评测数据必须继续保留。


## 7. 性能参考

本次为**文本生成压测**，使用 SGLang serving benchmark（`bench.sh` 自动选择可用的 `sglang.bench_serving`，否则使用 `sglang.benchmark.serving`）。输入由 `random-ids` 生成，参数为 `random_range_ratio=1`、`seed=1`。

测试负载：

| 输入长度 | 输出长度 | 并发 | 每轮请求数 |
| --- | --- | --- | --- |
| 4K（4096） | 1K（1024） | 1 / 8 / 64 | 8 / 16 / 128 |
| 16K（16384） | 1K（1024） | 1 / 8 / 64 | 8 / 16 / 128 |

每档**连测两轮**：Round 1 预热、**Round 2 作为本报告记分轮**；不计算两轮平均值。**6 档全部完成，12 轮全部成功。** 共有 304 个成功请求（每轮 `8+16+128=152`，两轮合计 304），全部为本次日志记录的成功请求数。

```bash
bash bench.sh                  # 当前文本模型
# 后台执行时可使用：
# nohup bash bench.sh > bench/bench_run.log 2>&1 < /dev/null &
```

单档调用（`bench.sh` 中对 6 档 × 2 轮循环，`BENCH_MODULE` 为实际可用的 SGLang benchmark 模块）：

```bash
python3 -m "$BENCH_MODULE" \
  --backend sglang --host 127.0.0.1 --port 30000 \
  --model mimo-v2.6-9b --tokenizer /MiMo-V2.6-Distill-Qwen-9B \
  --dataset-name random-ids \
  --random-input-len 4096 --random-output-len 1024 \
  --random-range-ratio 1 \
  --max-concurrency 8 --num-prompts 16 --seed 1 \
  --output-file "bench/runs/20261125_171651_90754/raw/round2_4096_1024_c8.jsonl"
```

**第二轮结果（`bench/summary.md` 与 `bench/round2.jsonl` 逐档一致）：**

> `duration` 单位：秒；`request_throughput` 单位：requests/s；`output_throughput` 和 `total_throughput` 单位：tokens/s；TTFT、TPOT、E2E 单位：毫秒。**P99 代表延迟第 99 百分位值，并非平均值。**

| random_input_len | random_output_len | max_concurrency | completed | duration | request_throughput | output_throughput | total_throughput | mean_ttft_ms | p99_ttft_ms | mean_tpot_ms | p99_tpot_ms | mean_e2e_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 1024 | 1 | 8 | 134.17 | 0.06 | 61.06 | 305.29 | 367.62 | 394.91 | 16.03 | 16.19 | 16768.79 |
| 4096 | 1024 | 8 | 16 | 45.51 | 0.35 | 359.99 | 1799.94 | 1621.19 | 2407.43 | 20.65 | 21.89 | 22744.86 |
| 4096 | 1024 | 64 | 128 | 117.82 | 1.09 | 1112.43 | 5562.16 | 11705.76 | 19261.03 | 46.11 | 55.85 | 58879.82 |
| 16384 | 1024 | 1 | 8 | 145.18 | 0.06 | 56.43 | 959.25 | 363.07 | 561.29 | 17.38 | 17.53 | 18144.89 |
| 16384 | 1024 | 8 | 16 | 53.64 | 0.30 | 305.43 | 5192.39 | 1905.83 | 2637.49 | 24.34 | 25.42 | 26800.59 |
| 16384 | 1024 | 64 | 128 | 411.84 | 0.31 | 318.26 | 5410.36 | 101411.31 | 180872.41 | 70.96 | 128.52 | 173999.87 |

**关键成绩：** 4K / C64 的输出吞吐为 **1112.43 tok/s**；16K / C64 为 **318.26 tok/s**。16K / C64 的平均 TTFT **101411.31 ms**、P99 TTFT **180872.41 ms**、平均 E2E **173999.87 ms**，说明该档虽全部请求成功，但长输入、高并发下首 token 等待和端到端延迟明显较高。

原始文件：

- `bench/round1.jsonl`、`bench/round2.jsonl`、`bench/summary.md`。
- `bench/round1_*.log`、`bench/round2_*.log`（十二份单档日志）。
- `bench/runs/20261125_171651_90754/`，包含 `raw/` 的逐档 JSONL、运行环境 `environment.txt`、更完整的日志。
- `bench/bench_run.log`，保留逐档开始、完成、结果摘要；**该日志只是摘要，不能替代原始 JSONL**。



## 8. 注意事项

1. **不支持/失败负载：** 在这次文本基准中**无失败档位**，4K/16K × C1/C8/C64 共 12 轮均完成；但 **16K/C64 的平均 TTFT 超过 101 秒**，P99 TTFT 约 180.9 秒，应在评审中如实披露排队与延迟成本。
2. **模型参数与精度：** 未取得任何证据表明修改权重、架构、tokenizer、`generation_config.json` 或使用硬编码答案。`run.sh` 的服务参数及 `verify.py` 的测试设置已在第 4/6 节逐项列明；无法确认的权重 SHA256/下载快照应补全。
3. **实际日志存在的警告：** `server.log` 有 NUMA balancing 警告、Python 版本推荐及图捕获期间的 `Could not find CUDA installation. Please set CUDA_HOME environment variable.`；服务最后正常启动，Smoke 和压测完成。这些警告不能当作不存在，也不能仅凭警告认定本次测试失败。
4. **C64 库二进制兼容性：** 优化库包含目标架构的 DAT、CO、HSACO。换机器可以重用已归档的库，但需要 BW1000 / 兼容 DTK、驱动、框架与路径；仅重新下载约 19 GB 的模型**不足以复现 C64 成绩**。
5. **磁盘与持久化：** Notebook 系统盘 **50 GB**，本项目历史上曾出现 `No space left on device`。请核对 `/root/private_data` 实际所在文件系统容量、是否持久化，并在重新克隆 LFS 前检查 `df -h`；不要以删减 C64 必要文件代替容量规划。
6. **GitLab/LFS 提交状态：** 用户终端已经核对 `main` 远程 SHA 与本地 `8c40ec03ce27f729217873ebf9e57436589356bf` 一致，说明当时该完整提交已到达远程；LFS 有新对象上传完成日志。**尚未实际演示从空目录重新克隆并取回所有 LFS 对象**，需要最后做一次新目录验收（并确认 Private 仓库对评审开放访问）。
7. **镜像与脚本一致性：** 当前保存的 `env.sh` / `env.log` 包含历史 `IMAGE_NAME` 占位值，尽管镜像真实地址已确认；应修正 `env.sh` 后在真实环境重新采集 `env.log`，保留旧日志原样。`run.sh` 在 30000 端口被占用时会直接退出，并非自动复用已有进程。
8. **官方精度基线：** 现有 NVIDIA/B300 公开参考不是组委会官方 Baseline；GSM8K/MMLU 实测完成但官方 PASS **尚未判定**。不得把非同子集对照与模板中的容差当成官方认证。
9. **待补证据：** 文件存储规格和持久化挂载、模型实际下载/克隆命令、未提供的代理/服务映射信息、基础镜像升级前版本/额外依赖及源码补丁（如有）、平台截图和 `verify.py` 最终版本的自检哈希记录。
10. **提交红线：** 不得删改原始日志、伪造基线与分数、硬编码答案，亦不得修改模型权重/结构/tokenizer/采样语义绕过计算。报告若再次修订，仅可修改 README 的说明部分；原始 `env.log`、`verify_result.json`、`bench/round2.jsonl` 等保持原始状态。

**最终复现核查**（在一个全新目录中进行，确保能下载真实 LFS 二进制，而非仅有指针）：

```bash
git lfs install
git clone ssh://git@developer.sourcefind.cn:2222/mgpyqo6belfx/mimo-v2.6-distill-qwen-9b_dcu_bw1000.git mimo9b_recheck
cd mimo9b_recheck
git lfs pull

git lfs ls-files
test -s patches/rocblas_tuned_library_c64_17method/library_gpu5/GemmGenerality_AI.dat
test -s patches/rocblas_tuned_library_c64_17method/library_gpu5/GemmGeneralityAdd.dat
sha256sum patches/rocblas_tuned_library_c64_17method/library_gpu5/GemmGenerality_AI.dat \
          patches/rocblas_tuned_library_c64_17method/library_gpu5/GemmGeneralityAdd.dat
ls -l verify_result.json bench/round1.jsonl bench/round2.jsonl bench/summary.md
```

**本件结论：** BW1000 单卡上已完成启动、Smoke（PASS）、GSM8K **1222/1319 = 92.6459%**、MMLU **1062/1319 = 80.5155%**，以及 **6 档 × 2 轮全部成功**的文本基准。4K/C64、16K/C64 第二轮输出吞吐分别为 **1112.43** 与 **318.26 tok/s**；完整 P99 和 E2E 指标见上表。GitLab 远端已同步本次提交 SHA；**官方精度验收仍未判定，新环境端到端复现仍待实机验证**。
