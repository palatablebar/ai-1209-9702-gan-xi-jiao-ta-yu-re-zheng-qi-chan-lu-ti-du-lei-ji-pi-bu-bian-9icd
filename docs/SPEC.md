# 接口与数据契约规范 (`cdq_steam_accum`)

## 1. 核心数据契约

### 1.1 原始观测记录 (`QuenchObservation`)
- `record_id` (`str`): 样本唯一键（填充槽位以 `PAD-` 前缀或 `is_padding=True` 标识）
- `shift_id` (`str`): 班次标识（如 `SHIFT-A`, `SHIFT-B`, `SHIFT-C`）
- `chamber_id` (`str`): 干熄室编号（如 `CDQ-1`, `CDQ-2`, `CDQ-3`）
- `window_seq` (`int`): 时间窗序号
- `event_ts` (`float`): 传感采样时间戳
- `red_coke_temp_c` (`float`): 红焦入炉温度（℃）
- `circ_gas_flow_knm3h` (`float`): 循环风量（kNm³/h）
- `outlet_gas_temp_c` (`float`): 排焦气出口温度（℃）
- `inlet_gas_temp_c` (`float`): 循环气体入口温度（℃）
- `coke_flow_tph` (`float`): 排焦速率（t/h）
- `steam_yield_t_per_t` (`float`): 吨焦余热产汽量（t/t）
- `sample_weight` (`float`): 样本权重（默认 `1.0`，填充或无效样本归零）
- `is_padding` (`bool`): 是否为对齐填充槽位

### 1.2 规程快照 (`PolicySnapshot`)
- `version` (`str`): 规程版本号（如 `cdq-pol-v1`）
- `lock_version` (`int`): 乐观锁递增版本号
- `checksum` (`str`): 参数内容 SHA-256 前缀摘要
- `feature_means` (`tuple[float, ...]`) / `feature_scales` (`tuple[float, ...]`): 5 维特征均值与尺度
- `huber_delta` (`float`): Huber 阈值
- `base_lr` (`float`) / `lr_decay` (`float`) / `max_grad_norm` (`float`): 步长调度与梯度裁剪上限
- `chamber_min_samples` (`int`, 默认 `4`): 炉室自有数据更新的最小有效样本数，低于此值进入借邻炉判定
- `neighbor_borrow_strength` (`float`, 默认 `4.0`): 借邻炉收缩伪计数 λ，越大缺样炉室偏置越贴近全 fleet 模型
- `neighbor_divergence_threshold` (`float`, 默认 `0.12`): 缺样炉室与 fleet 参考残差发散上限，超限则暂缓更新

### 1.3 炉室状态 (`ChamberState`) 与检查点
- `ChamberState`: `chamber_id`、`offset`（炉室偏置，叠加在全局 `bias` 上）、`cum_samples`、`cum_weight`
- `CheckpointState` 在全局 `weights`/`bias` 之外同行持久化 `chambers`（炉室参数映射）与 `deferred_chambers`（暂缓炉室，按字典序），二者与参数在同一事务内提交，状态接口一次读出
- 批次提交状态取值：`COMMITTED` / `QUARANTINE_PARTIAL` / `DEFERRED`（全无可更新炉室时仅推进暂缓集，参数与步号不变）；回滚会将 `DEFERRED` 一并隔离

## 2. CLI 子命令契约

入口：`python3 -m cdq_steam_accum.cli`

- `demo`：使用内置多班次红焦产汽样例运行完整流水线与五态对拍，输出 JSON 诊断摘要（含版本、步数、回归权重、各态偏差及隔离统计）。
- `bench --items <N> --batch-size <B>`：运行规模化批次归约性能测试，输出耗时（ms）、吞吐（items/s）、P95 单批时延（ms）及 `tracemalloc` 峰值内存（KB）。
- `fault-replay`（别名 `fuzz`）：重放极值尺度、大偏移特征、零方差特征列、缺失热电偶哨兵、填充槽位、未来窗穿越样本及回滚后陈旧批次，输出每项检验通过情况。
- `serve --host <H> --port <P>`：启动 HTTP API 服务。

## 3. HTTP API 契约

基于标准库 `ThreadingHTTPServer`，统一返回 `application/json; charset=utf-8`：

| 方法与路径 | 说明 | 关键返回字段 |
|---|---|---|
| `GET /healthz` | 健康探针 | `status`, `active_policy_version`, `step_index` |
| `GET /routes` | 路由清单 | `routes` (列表) |
| `GET /api/v1/cdq/state` | 查询当前规程、回归权重、各炉室偏置与最新检查点（生效参数与暂缓炉室同一快照返回） | `policy`, `checkpoint`（含 `chambers`、`deferred_chambers`）, `committed_batches` |
| `POST /api/v1/cdq/batches` | 提交一批干熄焦产汽观测进行归约与参数更新（各干熄室经此现有入口按 `chamber_id` 报批；并发重试幂等，仅生效一次） | `status`（含 `DEFERRED`）, `batch_id`, `policy_version`, `step_index`, `weights`, `bias`, `quarantined_chambers`, `deferred_chambers`, `chamber_updates`, `chamber_divergences` |
| `POST /api/v1/cdq/policies/rollback` | 按目标版本与乐观锁版本执行规程与检查点回滚 | `status`, `active_policy`, `checkpoint`, `isolated_batches` |
| `GET /api/v1/cdq/audit` | 查询审计流水、回滚与隔离事件 | `events`, `batches` |
| 其他路径 | 未知路由 | `404 Not Found` |
