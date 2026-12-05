# Python API 统计

DeepEP 可按进程统计 Python 发起的 native API 调用次数与 Host 耗时。

## 启用

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TRMT_LOG_ENABLE` | `true` | 是否启用统计 |
| `TRMT_LOG_PATH` | `/dockerdata/.trmt/log` | 日志目录 |
| `TRMT_LOG_INTERVAL` | `60` | 日志汇总周期（秒，最小为 1） |
| `TRMT_LOG_CONSOLE_OUTPUT` | `false` | 是否同步输出到 stdout |

## 输出

日志写入 `<TRMT_LOG_PATH>/buffer.log`，每个周期输出：

```text
<YYYY-MM-DD HH:MM:SS.mmm>, <api_name>, <count>, <avg_ns>
```

启动时还会向 `<TRMT_LOG_PATH>/../deepep.config.json` 追加一行 NDJSON：

```json
{"deepep_version":"...","timestamp":"2026-12-05T..."}
```

单个 `buffer.log` 上限为 100 MiB，最多保留 5 个编号备份。

## 隔离与限制

- 业务线程直接向容量为 100000 的 `deque` 追加样本，不等待日志 I/O；队列满时直接丢弃后续记录，不维护额外丢弃计数。
- 单个 daemon 后台线程先异步尝试一次 config 写入，再执行周期统计落盘，不创建子进程，也不会重新执行训练入口脚本。
- 统计线程每秒将 pending 记录压缩到按 API 计数的 cache，达到 interval 后落盘。
- config 文件锁只做一次非阻塞获取。config 写入失败、日志锁超时或日志写入失败都会关闭统计，不重试。
- 统计告警不会影响业务线程，即使运行参数将 `RuntimeWarning` 升级为异常。
- 正常 `stop()` 会停止接收新记录并允许一次尾批写入，最多等待后台线程 1 秒。Python 线程不能从外部强制杀死；底层 `open/write` 永久卡住时，stop 会按预算返回，daemon 线程保留到进程退出。
- SIGKILL、写盘永久阻塞等异常退出无法保证内存中的尾批落盘。

耗时记录的是 native Host 调用边界，不包含异步 NPU kernel 的完整执行时间。
