> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# CDQ Steam Yield Gradient Accumulation (`cdq_steam_accum`)

干熄焦塔余热蒸汽产率梯度累积与批不变回归引擎（Pure Python 3.11 Standard Library）。

## 核心能力

- **跨班次窗控与填充掩码**：按班次（`shift_id`）与时间窗序号（`window_seq`）接入红焦循环风温、风量与余热锅炉产汽样本，隔离未来窗样本、缺失热电偶哨兵与填充记录。
- **炉室级产率建模与断线隔离**：在全局回归之上维护各干熄室偏置参数；单炉探头断线仅暂缓该炉室，健康炉室照常以有效读数训练，暂缓集随检查点原子持久化。
- **缺样炉室借邻炉稳定预测**：样本不足的炉室按系统判定借用邻炉（fleet）信号收缩更新，炉况发散超限时自动暂缓，避免被带偏。
- **确定性树形归约与稳健累积**：采用规范键排序的补偿成对二叉树归约，保证逐条、微批、合批、乱序与跨分片五态数值等价（含炉室判定与炉室参数一致）；结合 Huber 稳健梯度裁剪与步长衰减调度更新产率回归参数。
- **版控账本与回滚隔离**：基于 SQLite WAL 持久化规程版本、检查点快照、幂等批次提交与乐观锁回滚，回滚或撤回后自动隔离陈旧版本累积态；并发重试只生效一次，状态接口同一快照读出生效参数与暂缓炉室。
- **可观测 CLI 与 HTTP API**：提供 `demo`、`bench`、`fault-replay`（别名 `fuzz`）与 `serve` 子命令及标准库 HTTP 诊断服务。

## 目录结构

- `src/cdq_steam_accum/quench_window_in/`：红焦循环风温与产汽批接入、班次窗标定与填充标记
- `src/cdq_steam_accum/flue_sentinel_clean/`：特征缩放、缺失热电偶哨兵隔离与零贡献掩码
- `src/cdq_steam_accum/boiler_tree_reduce/`：规范排序补偿成对二叉树归约与分片合并
- `src/cdq_steam_accum/steam_step_sched/`：Huber 稳健梯度裁剪、步长衰减与参数累积
- `src/cdq_steam_accum/coke_outlier_gate/`：跨班次分歧校验、异常干熄室降权隔离与提交门控
- `src/cdq_steam_accum/cdq_policy_wal/`：SQLite WAL 规程版本账本、检查点快照、幂等提交与乐观锁回滚
- `src/cdq_steam_accum/quench_replay_probe/`：五态等价对拍与 `tracemalloc` 线性内存/时延基准
- `src/cdq_steam_accum/coordinator.py`：跨模块流水线编排与版本回滚协调
- `src/cdq_steam_accum/cli.py` & `src/cdq_steam_accum/http_api.py`：CLI 入口与 HTTP API 服务

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示、线性基准与故障回放
PYTHONPATH=src python3 -m cdq_steam_accum.cli demo
PYTHONPATH=src python3 -m cdq_steam_accum.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m cdq_steam_accum.cli fault-replay

# 启动 HTTP 服务（默认 0.0.0.0:8000，容器宿主机映射 18391:8000）
PYTHONPATH=src python3 -m cdq_steam_accum.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18391/healthz
docker compose down --remove-orphans
```
