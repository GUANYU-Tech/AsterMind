# AsterMind 星鉴前端 V1.0

## 遥感星座仿真

点、折线和多边形可以通过 [GeoJSON 拍摄订单](photo-orders.md) 单独提交或批量运行。支持按实际相机足迹核对拍摄覆盖及按时交付覆盖。

全球百请求示例按所选相机的像元数、波段数和位深计算每张原图的字节数。调度器逐盘检查从拍摄到预计地面收齐期间的块占用，同时保护已排定的拍摄任务。空间不足时，调度器会尝试其他候选卫星，或在请求允许的时间窗内推迟拍摄。固定时刻的请求只尝试该时刻。无法排入的任务在回放中显示拒绝原因。实际写入时仍按当时的存储状态检查。

选择「时段内完成并交付」后，填写最早拍摄时刻和地面收齐截止时刻，也可另设更早的最晚拍摄时刻。调度器从窗口起点按 1 秒步长尝试，并检查精确的窗口终点。同一请求的候选拍摄时刻共用到同一卫星的上注预测。规划检查预计交付，回放以实际地面收齐判定是否按时。

原图由一行 UTF-8 JSON 图像头（含换行）和紧随其后的 RAW 像元数据构成。图像头描述格式、行列数、波段数、位深、采样排列、位序和像元字节数。星上磁盘按完整文件的字节数分配块，通信按完整文件字节数传输。姿态、轨道、指向误差和磁盘余量由地面仿真系统记录。处理耗时和压缩比按像元数据大小计算；输出图像另带自己的头，文本结果按配置的文字字节数传输。

新批次的回放可以展开「运行耗时分解」。各阶段用单调时钟记录服务器用时，从请求校验到归档数据提交，独立列出排期和姿态引起的拓扑更新。计时不含浏览器渲染、HTTP 往返以及保存计时结果本身的开销。

在「新建任务」中点击「运行百请求交付演示」可复现固定输入。自定义场景可在运行前设置多条通信故障，回放中点击中断或恢复事件可定位到相应时刻。遇到排期冲突，执行时间线会显示调度器记录的冲突任务编号。运行记录保留最近五次归档，较早的回放自动清除。

在 `viz/workbench-v2` 下使用 Node.js 22.12+ 与 pnpm 11，运行 `pnpm install --frozen-lockfile` 和 `pnpm run build`。回到仓库根目录按下文启动 `python -B -m viz`。

原推理工作区入口为 `/workspace`。遥感前端位于同一服务的 `/v1.1/`，从 `/v1.1/tasks` 提交拍摄请求，从 `/v1.1/history` 找回运行记录。`/v1.1/replay` 默认打开最近一次全球百请求归档，可用 `batch`、`task` 和 `t` 指定批次、请求和仿真秒数。旧版定时拍照记录使用原版回放。回放需要相应的本地归档与下文的 Three.js 静态资源。

## Linux

使用 x86-64 Linux。以下以 Ubuntu 24.04 为例，安装 Git、C/C++ 编译器、Python 3.12、Node.js 和 npm。

```bash
sudo apt update
sudo apt install git build-essential python3.12 python3.12-venv nodejs npm
```

进入 AsterMind V1.0 的 Git 工作区根目录，继续[安装项目依赖](#安装项目依赖)。

## Windows

在 x64 Windows 上用 WSL 2 运行仿真服务。首次安装时，在管理员 PowerShell 中运行以下命令，按提示重启并完成 Ubuntu 用户初始化。[微软 WSL 安装文档](https://learn.microsoft.com/zh-cn/windows/wsl/install)

```powershell
wsl --install -d Ubuntu-24.04
```

从 Windows 开始菜单打开 Ubuntu 24.04。在 Ubuntu 终端执行上面的 [Linux 系统依赖安装命令](#linux)，将 AsterMind V1.0 仓库克隆到 Ubuntu 文件系统中，然后在仓库根目录继续以下步骤。服务启动后，在 Windows 浏览器访问页面。

## 安装项目依赖

在仓库根目录创建 Python 虚拟环境，安装仿真依赖和 vLLM 0.31 CPU 调度依赖。默认 Qwen3-4B 场景使用 vLLM 0.31。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  'numpy==2.2.6' 'astropy==6.1.3' 'astropy-iers-data==0.2026.5.11.1.8.52' \
  'sgp4==2.27' 'pydantic>=2.7,<3' 'jsonschema>=4.18,<5' 'PyYAML>=6,<7'
python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
  -r astermind/engine/compute/scheduler_runtime/requirements-vllm-0.31.lock
```

需要 vLLM 0.11 的场景可新建独立环境，将 `pip install --no-deps` 命令中的锁文件换成
`requirements-vllm-0.11-cpu.lock`。在启动服务之前，将 `ORBITServe_VLLM011_PYTHON` 设为该独立环境的 Python 路径，即可在同一服务中运行双池和默认单池编队。vLLM 0.30 的配置方法见 [AsterMind 安装说明](../astermind/README.md#setup)。

安装 Three.js，并复制完整场景和计算 Cell 页面加载的文件。三维预览需要支持 WebGL 2 的浏览器。

```bash
npm install --prefix viz --no-save --no-package-lock three@0.180.0
three_dir=viz/node_modules/three
mkdir -p viz/cell/vendor
cp "$three_dir"/build/three.module.js "$three_dir"/build/three.core.js viz/assets/
cp "$three_dir"/build/three.module.min.js "$three_dir"/build/three.core.min.js viz/cell/vendor/
cp "$three_dir"/examples/jsm/controls/OrbitControls.js viz/assets/
cp "$three_dir"/examples/jsm/controls/OrbitControls.js viz/cell/vendor/
```

品牌字体可选，浏览器默认使用系统字体。需要还原任务查询页字体时，将下载的 OTF 文件放到
`viz/cell/fonts/`。文件名为 `Switzer-Regular.otf`、`Switzer-Bold.otf`、
`MiSans-Regular.otf` 和 `MiSans-Semibold.otf`。
[Switzer](https://www.fontshare.com/fonts/switzer) · [MiSans](https://hyperos.mi.com/font/download)

## 启动服务并运行实验

四维装配和姿态实验与轨道传播在同一进程使用 SGP4 2.27。Basilisk 2.12.2 的上游包固定依赖 2.25。
在仓库根目录、前端所用的 Python 环境中运行以下命令，生成并安装本平台的适配包。
脚本保留上游算法和二进制，更新依赖声明和本地版本号，并重新生成 wheel 文件校验清单。

```bash
python -m pip install wheel
python scripts/prepare-basilisk-wheel.py
python -m pip install --find-links local/wheels 'bsk==2.12.2+astermind.1' 'sgp4==2.27' 'scipy>=1.10,<2'
```

如通过 pip 安装 AsterMind，`--find-links local/wheels` 与项目的 `.[attitude]` extra 可一起使用。
从工作台打开「卫星装配与姿态」或访问 `/attitude`。
页面将实例保存在当前浏览器，可选择一颗卫星观察或指定两颗进行激光链路对照。
装配时可填写每件设备的功耗及产热功率，单位均为 W。空值表示未填写，零表示已知为零。
点击在轨视图中的卫星即可查看本次仿真的全部装机设备。捕获中的链路画成虚线，接通后为实线，失锁后移除。
整星清单通过 `satellite.devices` 读取。旧场景的顶层 `devices` 用于声明网络端点，
加载时按归属星和设备 ID 归入这份清单。旧的通用终端保留未指定介质的类型。
装配页预演时，所有卫星的本体 +Z 轴持续指向地心，+X 轴沿轨道前进方向。后端动力学测试仍可独立使用无外力矩刚体传播。
后端接口 `POST /attitude/simulate` 接受三种姿态输入。默认 `nadir` 随轨道持续对地。`free` 由 Basilisk 传播无外力矩刚体，可给出机体系初始角速度（°/s）和三个主惯量（kg·m²）。`sequence` 对输入的带时标四元数作球面插值，给出规定的指向过程。它描述期望朝向，执行器力矩与闭环跟踪误差尚未建模。

例如，在仓库根目录运行以下 Python 代码，卫星在 0 至 10 秒间绕当地轨道系 +X 轴转动 20°，随后保持该偏角。每帧给出本体系到地固系的旋转矩阵。将 `attitude` 换成 `{"mode": "free", "omega_body_deg_s": [0, 0, 5]}` 即可在相同轨道上运行 Basilisk 自由转动算例。

```python
from math import sin, cos, radians
from viz.attitude_lab import simulate

half = radians(20) / 2
attitude = {"mode": "sequence", "samples": [
    {"time_s": 0, "quaternion_xyzw": [0, 0, 0, 1]},
    {"time_s": 10, "quaternion_xyzw": [sin(half), 0, 0, cos(half)]},
]}
result = simulate({"duration_s": 20, "satellites": [
    {"phase_deg": 0, "platform": {"id": "EO-1", "kind": "remote_sensing", "attitude": attitude}}
]})
print(result["versions"], result["frames"][10]["EO-1"]["body_to_itrs"])
```

安装点用米，安装轴为本体系单位向量。每台激光终端可分别配置方位和俯仰行程（°）、两轴转速（°/s）、初始指向和精跟踪误差（µrad）。新装终端留空时预指向邻星，行程和转速不限，仍须满足两端孔径通视、终端空闲和 2 秒捕获。共享限速光头换星时从上一个指向转动。已有场景显式保存的固定圆锥仍按原值计算，可在装配页恢复宽松默认。

遥感新场景默认每条星地链路上行 10 Gbps、下行 20 Gbps，每条星间激光链路每方向上限 200 Gbps。三个值可在「新建任务 → 星座与设备」修改，对应场景定义 `link_rates` 中的 `ground_uplink_gbps`、`ground_downlink_gbps` 和 `optical_terminal_gbps`。星地使用固定方向速率，星间使用 ISLSim 计算当时的可达速率，再取设备与场景上限。多流共享、传播和等待窗口另行计时。

新建物理场景默认将激光终端的精跟踪残差计入 ISLSim 带宽预算。在遥感星座仿真 的「新建任务 → 星座与设备」取消勾选「将激光终端指向误差计入链路带宽」，或在物理场景 JSON 的 `network` 中设置 `"dynamic_islsim_pointing_loss": false`，即可只使用链路配置的静态误差。两种设置都检查捕获与失锁。开启时，系统按发射方向使用实际选中的转台终端，将精跟踪残差从微弧度转换为弧度，再计算方向速率。`terminal_residual_urad` 记录终端残差，`pointing_error_rad` 记录实际预算输入，后者以配置的静态误差为下限。历史物理数据集沿用录制时的设置。

连续指向模式在姿态采样点、姿态指令变化点以及链路或轨道状态边界更新预算。`sample_hold` 按轨道采样判断终端可见性，共享光头换星时沿已分配的转台轨迹运动，建链完成时用当时的实际指向计算速率。候选链路按容量排序时使用分配终端前的标称预算。物理数据集保留各方向的速率变化供回放使用。修改开关或终端参数后，需重新生成物理数据集。

工作台的「遥感过境」页面（`/observation`）在同一仿真时钟上回放卫星过境、相机曝光、本星可选的 2×2 像元合并和地面收图。示例采用固定的 550 km 合成轨道与上海接收站，可改目标经纬度，或选择装配页中已保存的带相机卫星。选择原图直传只需相机和可用的下行终端，两种路径均可使用零个 Serving Cell。
页面可导入或导出姿态 JSON。`samples` 按 `time_s` 递增，从 0 秒起算。`quaternion_xyzw` 表示本体系到本地轨道系（+Z 对地心、+X 沿轨）的单位四元数。回放按相机真实视线与椭球交点显示曝光范围，接收图由随项目分发的地球底图投影生成。

工作台的「定时拍照」（`/observation?mode=fixed`）支持在指定仿真秒拍一张原图。选择卫星，输入拍摄时刻、相对对地姿态的偏航／俯仰／侧摆角，点击「提交拍摄任务」。示例由上海站在第 0 秒提交 256 B 指令，星地使用 30° 最低仰角、2 Mbit/s 链路及 0.1 s 建链时间。卫星按最短旋转路径，以 1°/s 机动并稳定 2 s。错过固定时刻会记录失败原因。有窗口时，通信引擎传输原图字节数，地面收齐后标记交付。单张拍照采用瞬时曝光。原图大小默认按选定相机的每边像元数、波段数和位深计算。遥感星先将影像记录写入 `Storage` 的块表，再发出 `image_ready`。地面收齐后，影像解锁，空间不足时可由设备自己的 LRU 淘汰。存储配置采用 `capacity_bytes` 和 `block_size_bytes`，默认分别为 1 GiB 和 1 MiB。

V2 拍摄请求先选原图回传、裁剪／压缩或 VLM。后两项可在遥感星或计算星执行。跨星处理在计算星收齐原图后进入处理队列。自定义场景默认优先直连，射频负责星地收发，激光负责遥感星与计算星之间的卸载。直连不可用时可走通信骨干；关闭通信星座后使用实际过站窗口。全球百请求示例保留纯中继配置。

裁剪／压缩可以直接填结果大小，也可以填压缩比，按 `原图字节数 ÷ 压缩比` 向上取整到 Byte。两种方式均按配置的每幅图处理时间运行，演示默认 512 KB 和 1 秒。VLM 的文字结果大小由用户填写。选择「简化估算（按原图字节数）」时，处理耗时按 `原图像元字节数 × 800,000 ÷ 有效每秒操作数` 估算。参考 3B 级模型将图像缩到约 448 × 448 后得到的 256 个视觉 token，再加约 64 个提示和输出 token，使用 `2 × 参数量 × token 数` 估算语言模型前向计算量，以默认 1536 × 1536 单波段 8 bit 原图折算约 80 万 FLOP/Byte。该近似用于演示，真实耗时需要用实际模型、板卡和影像实测校准。 [Qwen2.5-VL 模型资料](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) · [Transformer 推理计算量估算](https://proceedings.iclr.cc/paper_files/paper/2025/file/add3d389197ad2267f660ad060ef61f4-Paper-Conference.pdf#page=18)

遥感批次默认生成回放帧。长场景自动降低动画采样密度，24 小时场景默认每 30 秒记录一帧，同时保留轨迹末帧及姿态关键帧。API 可通过批次的 `replay_step_s` 指定间隔。动画采样与物理仿真步长、任务事件时刻独立。仅做批量性能对照时，可用 `viz.photo_batch.run_batch(payload, include_replay=False)` 跳过回放帧和历史归档。

同一目标可填写拍摄张数与间隔。API 字段为 `capture_count` 和 `capture_interval_s`。定时拍摄按间隔生成单图请求，窗口任务的每张图按间隔设置最早拍摄时刻，共用交付截止时间。每张图独立排程、处理和回传，回放显示所处序号。单次任务批次最多 1000 张。

`python -m viz.photo_scale --output <结果目录>` 运行 100、300、1000 张的全天负载，混合原图、压缩和千问单图处理。测试使用 60 秒链路指向采样、预设带宽以及 60 秒回放采样。归档保留各星全天首尾和机动关键帧。

`python -m viz.photo_fleet_scale --output <结果目录>` 运行 24 星、1000 和 10000 张的全天负载。每组连续拍摄 5 张，使用分开的上注站和接收站，按 120 秒采样链路指向及回放。每次运行保存构建、规划、执行和回放的计时及三条路径的交付统计。可通过 `--link-mode compare --counts 1000` 对照每次指令更新链路与按采样边界合并更新。相同场景通过 `--physical-output` 共用已构建的物理数据。万张上限仅用于此离线服务器入口，工作台仍限制为 1000 张。

H200 和 C500 GPU 可配置 `qwen_max_batch_size`（1–4，默认 1）及 `qwen_batch_wait_s`（默认 0.05 秒）。单图千问请求在实收影像后进入对应卡的队列，够一批或等到时间上限就开始执行。批内共享设备时段，一批结束后生成彼此独立的交付结果。每批分别估算视觉编码、Prefill 和 Decode。当前使用整批 Prefill，规划阶段按每张卡的单图时段预留资源。同一颗星装有多张 GPU 时，规划比较各张卡的空闲时段和预计处理耗时，选择最早完成的一张。执行使用指定设备，各卡可以并发处理并独立凑批。单条请求使用一张卡，任务回放显示执行设备编号。

V2 拍摄请求选择 VLM 后，默认用 Qwen2.5-VL-3B-Instruct 估时，也可选择 EarthDial-4B RGB 或按原图字节数简化估算。模型估时从选中相机的原图尺寸计算视觉 token。千问将方图边长对齐到 28 的倍数，按检查点配置限制在 56–3584 像素。EarthDial 按演示切图策略估算，方图用一个 448 × 448 瓦片或四个瓦片加一张缩略图。单波段作为灰度读入，三波段默认按 1、2、3 读入，其他波段数需要明确填写 RGB 对应编号。文本输入 token 数包括聊天模板，输出 token 数包括 Prefill 生成的首个 token。回传字节数可独立配置。 [千问预处理配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/preprocessor_config.json) · [EarthDial 切图演示](https://github.com/hiyamdebary/EarthDial/blob/main/demo/model_worker.py)

排程及执行共用单卡 GPU 的 BF16 Roofline 估时，阶段按视觉编码与投影、Prefill、Decode 展示。千问的视觉编码器分 28 个窗口注意力层和 4 个全局注意力层。语言侧按 36 层相同的投影、GQA 注意力和 FFN 结构计价，Decode 的 KV 读取随上下文增长。执行星可选 H200 SXM 或沐曦 C500，复用已有 Fast Mode 硬件画像。Tensor 算力利用率默认 70%，HBM 带宽利用率默认采用所选 GPU 的 Fast Mode 设置，H200 为 96%，C500 为 100%。两项均可在设备页修改。C500 的简化估算使用手填有效算力。排程以及执行阶段的单图、合批估时均使用执行 GPU 的配置。估时假设模型权重已加载且启用 KV 缓存。估时覆盖主矩阵算子和主要显存流量，图像解码、缩放、分词及启动开销需要在真机校准时补充。 [Qwen2.5-VL 配置](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) [EarthDial RGB 配置](https://huggingface.co/akshaydudhane/EarthDial_4B_RGB/blob/ae752c478051e573d30fc6b8478d733f32d7d651/config.json) · [作者实现](https://github.com/hiyamdebary/EarthDial/blob/main/src/earthdial/model/internvl_chat/modeling_internvl_chat.py)

遥感星和计算星使用同一套 CPU／GPU 配置，支持手填有效算力或用设备 FP32 峰值乘有效比例。旧请求仍可使用 `processing_profile`。开发者可通过 `PointingModel.pose` 查询指定时刻的姿态，用 `photo_target.find_capture_windows` 按给定姿态查询采样得到的几何可拍窗口。

页面会保存任务 ID 和可重新打开的回放地址。输入 ID 点击「查询时间线」，或打开 `/observation?mode=fixed&task=<任务ID>`，可以查看同一次运行，并点击任一事件定位回放。接口 `GET /observation/task?id=<任务ID>` 返回原始请求字段、姿态、执行事件、上下行传输片段和结果。记录存放在 `viz/.runtime/fixed-photo.sqlite`。

定时拍照可选原图直传、本星裁剪、本星压缩或跨星处理。裁剪／压缩按输入字节的 1/5 估算结果，跨星处理按 1/2 估算，均向上取整。处理耗时为输入字节数除以处理吞吐量（示例为 2,000,000 B/s）。跨星示例由遥感星将整份原图交给同轨前方 2° 的 SW-CPU-01，该星处理完成后向上海站发送结果。星间和星地传输使用通信引擎的实际路由、窗口与容量。点击时间线事件可检查每段数据量及路径。

勾选「安排下一次拍摄」可在同一颗遥感星、同一时钟上提交两条独立指令。空档足够时先回正再准备下一拍；回正再转向来不及、而直接转向可行时，从第一拍姿态直接转向第二拍。两条任务分别保留 ID，可通过「查看任务」切换。姿态面板显示相对对地坐标系的偏航、俯仰、侧摆角以及两次拍摄的机动与稳定时刻。

条带采集可在完整场景的 `observations` 数组中配置，也可通过 `POST /observation/simulate` 预览杭州过境。以下是预览请求。将其中的 `strip` 对象放入 `observations` 即可复用同一任务。

```json
{
  "strip": {
    "mode": "strip", "id": "HZ-strip", "satellite": "SW-EO-01", "camera": "PAN-1",
    "ground_station": "Shanghai-RX", "start_s": 91, "end_s": 95, "line_rate_hz": 128,
    "target": {"name": "Hangzhou", "west_deg": 119.9, "east_deg": 120.4, "south_deg": 30.1, "north_deg": 30.5}
  }
}
```

采集严格使用指定的起止时刻，转台在扫描期间保持当前角度。线阵沿相机成像平面的 up 轴排列，默认对地安装时沿星体 +Y 横跨飞行方向。每行按该行曝光中点的姿态投影到 WGS84。末行按剩余时长采样。条带与目标矩形有交集时交付整条 RGB 影像。星上存储按无限容量计，采集结束即就绪，下传服从通信窗口和共享带宽。预览接口返回 PNG，单次预览最多 8192 行。

结果中的 `geometry.times_s` 同时标记姿态和地面轨迹；`scanline_indices` 指向各像素行的时刻。`body_to_itrs_xyzw` 为本体系到地固系的单位四元数。`left_center_right_lon_lat_deg` 按左端、中心、右端保存各时刻的经纬度，`widths_km` 和 `length_km` 分别为各时刻的地表幅宽和中心轨迹累计长度。

在仓库根目录运行。首次启动会自动编译所需的 C/C++ 扩展。

```bash
source .venv/bin/activate
export ORBITSERVE_ISLSIM_ROOT="$PWD/astermind/builder/islsim"
python -B -m viz
```

在浏览器打开[本地仿真平台](http://localhost:8766/)，直接选择「完整场景仿真」或「算力编队仿真」。也可以访问[健康检查](http://localhost:8766/health)，确认返回的 `status` 为 `ok`。[Windows 浏览器访问 WSL 服务](https://learn.microsoft.com/zh-cn/windows/wsl/networking)

- **计算 Cell**。打开[计算 Cell](http://localhost:8766/cell/)，沿用默认 Qwen3-4B 配置，预览拓扑后进入任务配置并运行仿真。完成后在仿真结果页查看报告。
- **完整场景**。从首页进入工作区，在物理场景的「计算星座与编队」中设置 Cell 数量，逐个编辑编队或将一个 Cell 的配置作为整座模板，生成拓扑数据后在场景编辑页面配置业务请求。保存场景并启动仿真，完成后在实验结果页查看报告。

两个工作区都可以选择 Detail Mode 或 Fast Mode。Fast Mode 由 vLLM 0.30 调度，需要在启动服务时设置 `ORBITServe_VLLM030_SOURCE` 和 `ORBITServe_VLLM030_PYTHON`。需要显存投影的组合，可把对应硬件、并行布局和请求上限的策略 JSON 放到 `viz/.runtime/memory-policies/`，刷新页面后在调度参数中选择。

两个工作区的任务均可持续运行至完成。旧编队配置中的 `runtime.timeout_seconds` 会被忽略。完整场景的「仿真时长」定义轨道和链路需要模拟的时间跨度。

在启动终端按 `Ctrl+C` 停止服务。运行产物保存在 `viz/.runtime/`。
