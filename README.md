# 语音输入 · VoiceInput

Windows x64 离线语音输入工具（当前版本 **0.6.0-p3**），参考并基于 [CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline) 使用 **Rust** 重构。保留实时听写、热词替换、音视频文件转录三项核心功能，日常运行无需 Python，默认搭载 Qwen3-ASR 1.7B 量化版（INT4/Q4_K，可选 0.6B）。

---

## 与上游 CapsWriter-Offline 对比

### 架构与功能对比

| 对比维度 | 上游 CapsWriter-Offline | VoiceInput (0.6.0-p3) |
| --- | --- | --- |
| 运行时与语言 | Python（需完整 Python 运行环境） | **Rust 单一原生 EXE**（日常运行无需 Python） |
| 进程与入口 | `start_server` + `start_client` 双启动器 | **单入口 `语音输入.exe`**，托盘常驻 + 按需拉起 worker |
| 闲置内存管理 | 服务端常驻或依赖 Python GC | **独立 worker 进程自动退出**（ASR 120s / 对齐器 10s），闲置完全归还内存 |
| 推理与内存优化 | 标准 ONNX / llama.cpp 加载 | ONNX 外置权重零拷贝、动态上下文、Vulkan 持久管线缓存与 4×1 MiB 有界上传 |
| 模型选择与下载 | 手动下载并放置模型包 | 默认 1.7B / 可选 0.6B，**内置断点续传、SHA256 校验与自动外置权重转换** |
| 功能定位 | 含听写、热词、转录及 AI 润色/日记/UDP 等 | 聚焦**实时听写、热词替换、音视频转录（TXT/JSON/SRT）**，支持可选 Silero VAD 与 JSON 自动化接口 |

### 实测性能与内存对比（按同模型控制变量）

> 测试环境：Windows x64，Intel Core i9-14900HX / RTX 5060 Laptop，CPU 8/1 编码 + Vulkan 解码。详细多轮数据与口径见 [优化历史](docs/optimization-history.md) 与 [持续内存优化报告](docs/memory-optimization.md)。

**1. 同模型 Qwen3-ASR 0.6B 对照（同机、同模型、3 轮中位数）**

| 指标 | 上游 Python 0.6B | VoiceInput Rust 0.6B | 变化 |
| --- | ---: | ---: | ---: |
| 热态私有提交 | 1426.44 MiB | **1272.31 MiB** | **-10.8%** |
| 热态工作集 | 296.15 MiB | **177.84 MiB** | **-40.0%** |
| 请求响应中位 | 186.25 ms | **164.78 ms** | **-11.5%** |

**2. 同模型 Qwen3-ASR 1.7B 对照（严格控制变量，16 条多语种及真实录音 + 68s 长音频，3 轮中位数）**

> 上游原版 Python 1.7B 在历史 29 条固定输入热态下私有提交中位数为 **5814.10 MiB**（工作集 **1493.64 MiB**）。下表将 **“换模型（FP16/Q5 → INT4/Q4）”** 与 **“同模型参数调优（8t → 6t + arena_shrink + dev_init）”** 分列展示（FP16 与 INT4 平均字符相似度 **98.21%**，调优前后 16/16 逐字一致）：

| 场景 / 指标（1.7B） | ① 0.6.0-p2 (FP16/Q5, 8t) | ② 仅换模型 (INT4/Q4, 8t) | 纯换模型 (② vs ①) | ③ 0.6.0-p3 (INT4/Q4, 6t调优) | 纯调优 (③ vs ②) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 磁盘模型总大小 | 2,107.1 MB | **1,468.1 MB** | **-30.3%** | 1,468.1 MB | 0% |
| 进程树峰值私有提交 | 2,852.2 MiB | **1,858.0 MiB** | **-34.9%** | **1,854.2 MiB** | -0.2% |
| Worker OS 峰值工作集 | 1,925.8 MiB | **1,391.1 MiB** | **-27.8%** | **1,389.4 MiB** | -0.1% |
| 热态稳态工作集 | 739.9 MiB | **263.9 MiB** | **-64.3%** | **262.3 MiB** | -0.6% |
| Vulkan 显存模型缓冲 | 1,193.9 MiB | **1,050.4 MiB** | **-12.0%** | 1,050.4 MiB | 0% |
| 进程树总 CPU 时间 | — | 24.02 s | — | **22.55 s** | **-6.1%** |
| 冷启动首句（5.6s 中文） | 1.834 s | **1.284 s** | **-30.0%** | 1.318 s | +2.6% |
| 14 条热态混合总耗时 | 5.843 s | **3.143 s** | **-46.2%** | 3.389 s | +7.8% |
| 68 秒长音频热态转写 | 3.824 s | **2.946 s** | **-23.0%** | 3.195 s | +8.5% |

---

## 快速开始

1. 前往 [Releases](https://github.com/gura8390/VoiceInput/releases) 下载最新 `VoiceInput-v0.6.0-p3-Windows-x64.zip` 并解压到任意目录（不含大体积模型）。
2. 双击运行 **`语音输入.exe`**。
3. 首次运行缺少模型时，右键托盘图标点击 **“下载模型”**（或在命令行运行 `语音输入.exe download-models`），程序会自动断点续传、校验 SHA256 并完成外置权重转换。
4. 长按 **`CapsLock`** 或 **鼠标侧键 X2** 超过 0.3 秒开始听写，松开即自动输入；短按正常触发原按键。

### 常用命令

```powershell
# 启动桌面托盘（默认按 config/settings.json，预设为 1.7b）
.\语音输入.exe

# 临时切换 0.6B / 1.7B 模型（不修改配置文件）
.\语音输入.exe --asr-model 0.6b
.\语音输入.exe --asr-model 1.7b

# 下载并校验当前模型（加 --all 同时下载 0.6B 与 1.7B）
.\语音输入.exe download-models
.\语音输入.exe download-models --all

# 转录音视频文件（输出 TXT / JSON / SRT）
.\语音输入.exe transcribe '.\sample.wav' --output-dir '.\output'
```

> 如需代理或镜像，可在 `config/settings.json` 中配置 `model_mirror_base`，或直接使用系统代理 / `HTTPS_PROXY` 环境变量。

---

## 更多文档

- [使用说明](docs/使用说明.md) — 托盘操作、热词规则与配置项详解
- [目录结构与迁移](docs/layout.md) — 运行目录规范与旧版迁移指引
- [持续内存优化报告](docs/memory-optimization.md) / [优化历史](docs/optimization-history.md) — 完整基准测试与技术路线记录
- [AI 自动化接口](docs/ai-automation.md) — 结构化 JSON CLI 调用说明
- [从零完整复现手册](docs/reproduce.md) — 源码构建、llama.cpp 补丁与全部模型/运行库哈希清单

## 许可与致谢

本项目采用 **MIT License**（见 [LICENSE](LICENSE)）。核心交互、热词、格式化与字幕算法参考并移植自 [CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline)（Copyright (c) 2026 Haujet Zhao, MIT），第三方组件与原生库声明见 [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt)。
