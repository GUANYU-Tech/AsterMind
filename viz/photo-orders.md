# 用 JSON 调度点、线和区域拍摄

本接口沿用 [Planet Flexible Tasking 的订单字段](https://docs.planet.com/develop/apis/tasking/flexible_tasking/)和 GeoJSON 经纬度顺序。所有计算均在本地仿真器里完成，不会向 Planet 下单。

## 运行

使用项目的遥感仿真环境，需要 SGP4 2.27、项目适配版 Basilisk 和 `pyproject.toml` 中的 `attitude` 依赖。原有环境需新增 Shapely 2.1 及 pyproj 3.6 或更高的兼容版本。

在仓库根目录运行[三个订单的示例](../examples/native/photo-orders.json)。命令行不改动桌面运行记录。

```bash
python -m viz.photo_orders examples/native/photo-orders.json --output local/results/photo-orders.json
```

也可以把相同 JSON 提交到现有的 `POST /photo-batch/run`，由服务保存记录。用 `GET /photo-batch/task?batch=批次ID&task=订单ID` 查整单各景的执行事件，或用单景 ID 查某一次拍摄。查询参数中的 ID 应做 URL 编码。

## 单个区域

```json
{
  "id": "hangzhou-area",
  "name": "杭州区域覆盖实验",
  "product": "Flexible Tasking",
  "geometry": {
    "type": "Polygon",
    "coordinates": [[[119.65, 29.95], [120.75, 29.95], [120.75, 30.65], [119.65, 30.65], [119.65, 29.95]]]
  },
  "start_time": "2026-05-01T00:01:05Z",
  "end_time": "2026-05-01T00:02:25Z",
  "ground_station": "Shanghai-RX",
  "delivery_deadline_s": 175,
  "processing": "raw"
}
```

单个订单使用内置的上海过境场景。批量时把多个订单放进 `requests` 数组，外层可继续填写 `scenario`、`definition`、`faults` 等已有字段。内置场景示例的目标和任务时间是实验参数。

| 字段 | 说明 |
|---|---|
| `id`、`name` | `id` 在批次内唯一。只填显示名时按位置生成 `order-0001` 等编号。 |
| `geometry` | GeoJSON 几何对象，WGS84 坐标固定为 `[经度, 纬度]`。系统自动求姿态。 |
| `start_time`、`end_time` | 带时区的 ISO 8601 拍摄窗口。内置场景历元为 `2026-05-01T00:00:00Z`，长度 180 秒。绝对时间需落在所用场景内。 |
| `capture_s`、`latest_capture_s` | 与绝对时间对应的仿真秒字段。只给 `capture_s` 表示必须在该时刻拍摄。不给拍摄时间则尝试从提交到场景结束。 |
| `submitted_s`、`delivery_deadline_s` | 提交时间默认 0。交付期限约束地面收到结果的时间，与拍摄窗口独立。 |
| `ground_station`、`uplink_station` | 回传站和上注站。内置上海场景默认回传上海，其他场景应指定回传站。未给上注站时与回传站相同。 |
| `processing` | 默认原图 `raw`。也可沿用 `compress`、`crop`、`local`、`remote` 及原有处理参数，每景独立计算。 |
| `imaging_candidates`、`compute_candidates` | 可选的拍摄星、跨星计算候选名单。未指定时由调度器选星。 |

仿真引擎的 `PhotoRequest` 也能直接接收 `geometry` 和 `width_m`，使用原生的 ID、地面站及相对秒字段。外层适配器负责解析 ISO 时间、名称和示例场景默认值。

## 三种目标的完成条件

| 几何类型 | 写法和验收 |
|---|---|
| `Point` | `[121.47, 31.23]`。目标点落入一张真实执行的影像足迹即拍全。 |
| `LineString` | `[[120.70,30.80],[121.85,31.15]]`。至少两个点，省略 `width_m` 时按整条折线长度验收。指定 `width_m: 4000` 后按中心线两侧各 2 km、两端带圆头的走廊面积验收。 |
| `Polygon` | 第一个环为外边界，后续环为排除区域。每个环首尾相同，拒绝自相交边界。只有全部目标面积都拍到才算完整。 |

## 排程与核验

1. 将目标投影到以区域附近为中心的 WGS84 等面积平面。按候选相机的最小星下点视场直径留出 5% 余量，以满足对角线约束的最少网格数分景。只保留和目标相交的部分。
2. 按行往返安排各景。已被先前计划覆盖的部分会从后续目标扣除。候选帧需覆盖本景剩余区域，仍须通过原有上注、机动稳定、设备、存储、处理及下传约束。各景可由不同卫星完成。可行性按秒搜索并检查窗口终点，采用启发式排程，不能保证找到全部可行解。
3. 根据曝光时的轨道、实际姿态、相机安装偏移和方向，以 128 条边界射线求相机圆锥与 WGS84 椭球的交线，截去越过地平线的部分。球形星体可能遮挡时使用能保证无遮挡的保守视角。覆盖面积和走廊长度是数值近似。
4. 单景只有写入完成才计入拍摄覆盖，只有按时收到指定产品才计入交付覆盖。每次从尚未覆盖的几何范围扣除本景足迹，重叠区域不重复计数。计算以剩余几何为空判断完成，不用四舍五入的百分比。
5. 批次结果中，`orders` 按原订单汇总，`missions` 按实际尝试的单景保存事件、失败原因和成功拍摄后的 `observation.acquisition.footprint`。`orders[id].capture` 和 `orders[id].delivery` 各自提供 `complete`、`coverage_fraction`、`complete_s`、`missing_geometry` 和 `frame_count`。完成状态为 `completed`、`partial` 或 `failed`。原生仿真结果中的订单表名为 `photo_orders`。
6. 默认批次上限为 1,000 景，按展开后的拍摄次数检查。几何订单自动分景，不能再使用重复连拍参数指定照片数。原有固定姿态、点目标和连拍接口可继续使用。

## 模型边界

这里使用多景帧式曝光，可以跨星或跨时刻补齐。点目标按点验收，线目标不承诺 [Planet Tanager 单次过境连续推扫](https://docs.planet.com/guides/tanager-linestring-tasking/)。覆盖按来源影像的地理足迹统计。压缩、裁剪、检测等任务按已交付结果对应的来源景统计，未模拟像素级产品拼接、裁剪后的实际边界、云遮挡或画质验收。结果中的几何数据可以用于 GIS 复核。
