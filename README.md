# WanderRoute / ROUTE

WanderRoute 是基于 Cumulative Windowed Variation Excess（CWVE）的在线路由器。
它监测小模型生成 token 的 logprob 变化，在累计分数达到阈值时停止小模型，
并调用大模型完整求解。在线推理使用 OpenAI Python SDK，检测器和离线校准使用
Python 标准库。需要 Python 3.10 或更高版本。

AIME 完整实验入口见 [examples/aime/README.md](examples/aime/README.md)：
使用本地 AIME 2024 开发集校准阈值，在 AIME 2025 全部 30 题上评测，支持五个 seed、
整数答案评分、断点续跑及 Small-only / Large-only 基线。

## CWVE 检测器

默认 `w=32, c=3, m=c*w=96, kappa=0.10`。令 `lp[t]` 为小模型每个生成 token
的自然对数概率，CWVE 依次计算：

```text
v[t]  = abs(lp[t] - lp[t-1])
V[t]  = sum(最近至多 w 个 v)
mu[t] = mean(此前至多 m 个 V，不含当前 V[t])
E[t]  = V[t] - mu[t] - kappa
S[t]  = max(0, S[t-1] + E[t])
route = 第一次 S[t] >= h
```

首 token 记录 `lp`；第二个 token 初始化 `mu[2]=V[2]`，随后每步使用已有的
窗口历史更新基线和分数。每个 query 新建检测器，检测器每 token 为 O(1) 时间、
O(w+m) 内存。第一次越阈值就关闭小模型流，将**原始 messages** 交给大模型完整重解。
没有触发则返回小模型答案。`trigger_token` 为从 1 开始计数的位置。

开发集分数为 `S*=max_t S[t]`。`calibrate` 使用轨迹分数选择最接近目标开发集路由率
的正阈值，距离相同则选择较低路由率。
同分样本一起路由，零分样本不会被正阈值路由。因此有限样本或同分较多时，实际开发集
路由率可以偏离目标。阈值在测试前冻结，测试集实际路由率单独报告。

## 目录

```text
route/
  pyproject.toml
  wanderroute/
    detector.py       # CWVE 递推和轨迹打分
    calibration.py    # 无标签开发集预算校准、可保存的阈值配置
    routing.py        # 小模型流式监测和大模型 full re-solve
    cli.py            # collect / calibrate / run / replay
    aime.py           # AIME 数据读取、校准、在线评测、整数评分和汇总
  examples/aime/      # AIME 运行说明和 shell 入口
  tests/              # 公式对照、校准、流式路由及 CLI 测试
```

## 安装与输入

```bash
cd route
python -m pip install -e .
python -m wanderroute --help
python -m wanderroute.aime --help
```

输入为 JSONL，每行一个独立 query。可以使用 `question`，或完整的 `messages`：

```json
{"id":"q1","question":"What is 2 + 2? Give the final answer in \\boxed{}."}
{"id":"q2","messages":[{"role":"system","content":"Answer carefully."},{"role":"user","content":"Your problem here"}]}
```

`question` 直接变成 user message；任务模板、选项、few-shot 示例和检索上下文由调用方
通过 `messages` 提供。使用者为具体任务准备输入模板、检索上下文和答案评分器。

## 1. 收集开发集小模型轨迹

开发集轨迹收集需要已经启动的 OpenAI-compatible 小模型端点；在线路由还需要大模型端点。
小模型端点必须支持流式
`logprobs=True`，并覆盖所有生成 token，包括 thinking token。Qwen 推荐以原始
thinking 文本输出，不单独启用 reasoning parser；若端点只给最终答案的 logprobs，
检测不到完整推理过程，本实现遇到没有 logprobs 的文本片段会报错。
metadata/usage-only chunk 可以没有 logprobs。

```bash
python -m wanderroute collect \
  --data dev.jsonl --out outputs/dev_traces.jsonl \
  --small-url http://localhost:8100/v1 --small-model Qwen3-1.7B \
  --seed 0 --max-tokens 32768
```

默认 temperature=0.6、top_p=0.95、thinking=on。`--thinking omit` 可用于不接受
vLLM chat-template 参数的端点，`--thinking off` 关闭 thinking。校准与测试应使用相同的
小模型、任务模板和生成配置。API key 从 `SMALL_API_KEY` / `LARGE_API_KEY` 读取；
本地无认证服务默认使用 `EMPTY`，也可用 `--small-key-env` / `--large-key-env` 指定变量名。

服务的 context window 必须容纳 **prompt + max_tokens**；若配置不足，应提高服务端
上下文长度或显式降低 `--max-tokens`。客户端按指定的 `max_tokens` 请求生成。
收集结果保留 `finish_reason` 和 `truncated`，便于识别因 token cap 截断的样本。
收集阶段输出的 `peak` 仅作参考；校准始终按指定参数从 `logprobs` 重算。

## 2. 在开发集上校准并冻结阈值

```bash
python -m wanderroute calibrate \
  --data outputs/dev_traces.jsonl --out outputs/calibration.json \
  --target 0.30 --w 32 --c 3 --kappa 0.10
```

也可以复用已有轨迹，每行只需要 `{"logprobs":[-0.2,-0.5,-0.1]}`；数组必须非空，
所有元素都必须是有限且不大于零的 logprob。输出配置记录方法标识、检测器参数、阈值、
目标路由率、实际开发集路由率和样本数。不要使用测试轨迹生成此文件。

输入文件由调用方划分为独立的开发集和测试集，保持题目 ID 不重叠。
使用多个 seed 时，为各 seed 单独收集、校准和评估。

## 3. 在线路由测试集

```bash
python -m wanderroute run \
  --data test.jsonl --out outputs/predictions.jsonl \
  --calibration outputs/calibration.json \
  --small-url http://localhost:8100/v1 --small-model Qwen3-1.7B \
  --large-url http://localhost:8101/v1 --large-model Qwen3-32B \
  --seed 0 --max-tokens 32768
```

逐行输出答案、使用模型、是否路由、触发位置、分数、截断状态和配置；标准输出报告实际 RR。
每个 chunk 内有多个 token 时也逐 token 检测。小模型缺失 logprobs、流中断、API 失败等
情况会显式报错，已完成行保留。输出文件须不存在，避免覆盖已有结果。

`small_tokens_observed` 只计算客户端实际检查的 token；关闭连接前服务端可能已经多生成
若干 token，因此它不是服务端计费或实际 GPU 开销测量。`peak` 是截至停止时的峰值，
路由样本没有继续生成小模型的完整轨迹。大模型 `large_tokens` 来自 API usage，缺失为 null。
准确率评估需要任务对应的答案评分器。RCC 计算需要各模型输出长度、模型参数量，
以及 Large-only 输出长度作为归一化依据。

## 4. 无模型服务的离线回放

```bash
python -m wanderroute replay \
  --data test_traces.jsonl --calibration outputs/calibration.json \
  --out outputs/replay.jsonl
```

按冻结阈值回放到首次越阈值，输出路由位置与 RR。已有完整小模型轨迹的离线回放不会
节省已经消耗的生成计算。

Python 调用：

```python
from wanderroute import CWVE, DetectorConfig, calibrate

config = DetectorConfig(w=32, c=3, kappa=0.10)
calibration = calibrate(dev_logprob_sequences, target=0.30, config=config)
detector = CWVE(calibration.detector, calibration.threshold)
for token_logprob in live_token_logprobs:
    if detector.update(token_logprob).crossed:
        break  # 关闭小模型生成，用原始 query 调用大模型
```

## 测试

```bash
python -m unittest discover -s tests -v
```

测试覆盖 CWVE 逐步数值计算、阈值校准、首次越阈值、流式连接关闭、大模型完整求解，
以及校准配置保存和命令行回放。流式 API 测试使用模拟客户端，可在本地直接运行。
