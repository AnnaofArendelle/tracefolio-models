# 图像输入策略验证记录

2026-12-02，`bounded-raster-v1` 已通过本地集成及双Linux架构原生包准入，模型修复版已发行。以下记录区分源码检查、候选包、最终发行与未覆盖的能力，不能用合成用例宣称 OCR 准确率。

本轮模型发行版本为0.1.3，CI从根 `VERSION` 读取并追加源码提交，避免沿用0.1.2版本标识。Python开发项目的 `0.1.0.dev0` 元数据不作为运行包版本；协议版本、既有冻结请求与候选实测身份均未改写。最终发行包已以合并后源码重新构建和验收。

## 已执行

- 固定 Python 3.12 解释器、锁定 pytest 8.4.2 与 ruff 0.14.4；worker 源码、测试和构建脚本静态检查及格式检查通过。
- Python 源码套件：81 通过、8 跳过。8 项跳过均因当时未提供已构建的 FFmpeg；随后连接已有固定媒体运行时，媒体两文件共13项全部通过。该补验与81项有重叠，不相加宣称94项。
- 新用例涵盖真实的16MP以上 Pillow 准备、源边界、八方向、区域原图映射、1像素边缘区域、四种人工旋转、校正后的区域、OCR候选、描述裁剪和姿态逐轴映射；包含 TIFF LONG/0 方向通过显式覆盖输入，以及旧请求与新小图请求的兼容。
- 首次姿态映射断言因等价浮点值的末位差异失败；断言改为近似比较后通过，映射实现未因此改变。首次候选文件校验误用旧系统 Python，缺少 `hashlib.file_digest`，在哈希校验前退出；改用固定解释器后全部4017个候选成员通过，不能把首次失败归因为包内容损坏。
- 以已安装包只读复制建立独立本地候选，覆盖已变更的 worker 源码并重算所有成员与worker身份；原运行包对应成员核对未变。候选tar为688592611字节，SHA256 `f4f04c6a68b85b0200a8ac805b1a90d427963e023abd1a251da8f8244e65be58`，仅作本地集成输入，不是已发行包。
- 候选解释器导入 `protocol.dispatch` 与 `image_input` 后，`numpy`、`cv2`、`onnxruntime`、`rapidocr`、`sherpa_onnx`、`pypdfium2` 均未加载；仅导入进程峰值为27772KiB。`rapid` 顶层只读取小型配置，模型库在执行识别时才导入。这不是32MP资源测试。
- 四模式生成器已用32×16小图检查，保存后模式及尺寸一致，16位色块数值覆盖0、1、254、255、256、1024、32768、65535。
- 草稿PR的首次远端源码检查 `46692708813` 通过：81通过、8媒体跳过，耗时4.77秒；47个Python文件静态/格式检查通过。该检查没有运行模型或发布Release。
- 四种精确32MP PNG已按以下脚本在Linux amd64顺序生成并完成独立准备，期间没有同时运行模型基准。每次先退出并回收后才开始下一次，进程组成员数始终为1；方向6的输出均为2828×5656 RGB PNG，原图及派生图SHA、回执、正常退出均通过。完整回执见[32MP准备资源结果](image-prepare-resource-32mp.json)，不是模型内存或识别准确率验收。

| 原始模式 | 总秒数 | 内核主进程峰值MiB | 200ms进程组采样峰值MiB |
|---|---:|---:|---:|
| RGB | 2.470 | 297.102 | 278.363 |
| RGBA | 2.707 | 296.836 | 260.195 |
| P | 2.253 | 297.559 | 273.438 |
| I;16 | 2.508 | 297.488 | 274.332 |

全部低于768MiB预算。离散RSS采样可能错过瞬时峰值，因此同时保留内核主进程峰值；本次进程组没有子进程。同期可能有另一个定向Go检查的编译竞争CPU，因此秒数只作本次耗时记录，不作为无竞争环境的性能对比；没有并行模型推理。

## 可复现32MP准备验证

在没有其他模型基准运行时，顺序执行以下命令。`RUNTIME` 是一个单独安装并校验过的候选运行包目录。两个输出目录必须尚不存在，避免覆盖原始证据。

```sh
"$RUNTIME/python/bin/python3.12" -I -B scripts/generate_image_input_fixtures.py build/image-input-fixtures-32mp
"$RUNTIME/python/bin/python3.12" -I -B scripts/measure_image_prepare.py "$RUNTIME" build/image-input-fixtures-32mp build/image-prepare-resource-32mp
```

生成器顺序写入8000×4000的RGB、RGBA、调色板及16位灰度PNG。固定8×4色块，含透明色；不创建图像大小的Python/NumPy数组。每个模式独立关闭后才生成下一个，清单保存模式、尺寸、Pillow版本、字节数和SHA。

测量器使用包内解释器与真实 `image-prepare` 协议，每个新进程独立进程组，退出并回收后才处理下一个。默认方向6覆盖旋转阶段；保存请求、原始事件、stderr、200ms进程组RSS采样及内核返回的主进程峰值。任一实测超过768MiB、超过测量器120秒总期限或回执核验失败即记录失败并停止。120秒是本测量器的总期限，不冒充产品启动/空闲期限分开计时。测量器核对RGB派生尺寸、输出SHA、原始SHA和原件未变；不执行识别模型。

## 原生构建准入

`scripts/build_pack.sh` 在运行包组装完成后、真实模型预检前，使用该包的固定Python依次生成四模式32MP样本并运行上述测量器。每次构建使用 `build/reports/image-prepare-<target>-<随机后缀>/`，保存生成清单、stderr、测量日志和每模式原始协议/RSS证据；失败直接阻止后续模型预检与打包，现有CI失败归档包含整个报告目录，重复构建不会覆盖上一次记录。

`verify_pack.py` 必须接收 `--image-prepare-report`，在加载模型前核对报告通过状态、四模式、固定策略/预算和当前runtime/worker摘要。完整资源报告嵌入现有 `tracefolio-models-acceptance-<target>.json` 的 `image_prepare_resource` 字段，继续进入原有SHA256SUMS，不增加发行附件数量。原有4001×4000准备预检保留，以覆盖两个轴分别取整的情形。

Linux amd64与arm64各自在原生runner的Ubuntu22.04容器中执行同一入口；两架构全部通过才发布。上述接线的shell语法、Python AST、47文件Ruff静态/格式及diff检查通过；没有为此重复本地32MP/模型测试。本次双架构原生构建已通过，独立证据见下节。

## 最终发行

PR [#1](https://github.com/AnnaofArendelle/tracefolio-models/pull/1) 在最终源码检查 [46697812833](https://github.com/AnnaofArendelle/tracefolio-models/actions/runs/46697812833) 通过后合并：81项通过、8项明确媒体跳过、47文件Ruff通过。合并源码 `e74bcd0f7d3790efacbd20c106f4f9c8c9f85684` 的原生流水线 [46698730405](https://github.com/AnnaofArendelle/tracefolio-models/actions/runs/46698730405) 双架构均通过四模式准备、OCR、ASR/VAD、对象/姿态、本地描述同一server复用及PDF/媒体验证。两边完整worker单元在提供媒体后均89项通过。

| 原生目标 | 准备阶段最高RSS字节 | runtime.json SHA256 |
|---|---:|---|
| linux-amd64 | 312721408 | `2c9cdf28ac28ecffe01367dcb0aa8515ccbe344ec23a8ea72277d88215d5a4dd` |
| linux-arm64 | 313409536 | `cc93b15e25f9a1088ff4359a3efd8a0f94f9ec92ddd4279c60dd03c168dfca89` |

两架构全部四模式均低于768MiB；主进程峰值与进程组采样同时保留。主程序另行通过258异常方向入口、三张真实大JPEG及旧方向样本的隔离实模，以及四模式32MP整链、大图预览和取消。RGB覆盖区域、多区域、校正、对象姿态及本地描述；四模式handler整进程树峰值878964736字节。主程序证据保存在其私有验收记录，不发布用户原图，不把合成图通过作为识别准确率。

发行 [models-e74bcd0f7d37](https://github.com/AnnaofArendelle/tracefolio-models/releases/tag/models-e74bcd0f7d37) 为非草稿、非预发行Latest，共13附件。包内版本为 `0.1.3-e74bcd0f7d3790efacbd20c106f4f9c8c9f85684`，worker源码摘要为 `943a2713e494661003a7bc45f2ee2be351263d005fc8c56a62be5541e2018f4f`，与本地候选的实模源码一致。

| 运行包 | 字节数 | SHA256 |
|---|---:|---|
| tracefolio-models-linux-amd64.tar.gz | 688592688 | `d66098bf046488176084a547c14499f3874f350827290d7c2fd3e20bf292c4b6` |
| tracefolio-models-linux-arm64.tar.gz | 657993391 | `6abcee1ef2487d3a4658088569d5943cf18906127c13e59e6800587bfbe49550` |

首次发布任务下载已测transfer时遇到HTTP/2 `PROTOCOL_ERROR`，未生成正式Release；保留首次日志，仅重跑failed publish，复用两份已测产物后成功，没有重跑或放宽准入。最终附件回下载的完整报告另见[发行核验摘要](model-release-e74bcd0-verification.json)。本机大响应遇到TLS提前断开，原错误与部分字节保留，改用HTTP/1.1字节区间续传；完整文件仍须核对GitHub摘要和SHA256SUMS。

## 保留的边界

- Windows/macOS完整运行包仍未准入；本次Linux双架构通过不外推这些平台。
- 无参考答案的原图识别不宣称准确率；独立资源门不替代模型整链实测。
- 本次不操作用户资料库、旧识别队列或旧任务冻结包，不自动迁移历史结果。
