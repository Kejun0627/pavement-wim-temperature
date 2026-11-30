# 用完整数据运行两版车重实验

在 GitHub 页面选择 **Code → Download ZIP**，解压后在项目根目录打开 PowerShell。也可以用 Git 克隆项目。下面的例子采用 Python 3.12，并通过虚拟环境里的解释器直接运行。

## 1 准备本地数据

把 `$dataset` 指向直接包含 `01_原始振动` 和 `02_标签与温度` 的那一层目录。数据可以放在仓库外。

| 文件 | 必需字段或内容 |
| --- | --- |
| `01_原始振动/<file>` | 每次过车一个 CSV，列为 `acce11` 至 `acce15`。两版采用 1000 Hz 和 1350 mV/g |
| `02_标签与温度/labels.csv` | `ts,file,pk_col,i0_local,i1_local,speed_kmh,n_axle,axle_type,gross_weight_t`。`plate` 可选，用于第一版未见车辆分组统计 |
| `02_标签与温度/vib_index.csv` | `ts,file,i0_local,i1_local`，与标签表一一对应 |
| `02_标签与温度/environment.csv` | `ts,T_plate_mean,T_air,T_plate_range`。温度单位为摄氏度 |
| `02_标签与温度/temperature_monthly.csv` | `hour,T_plate_mean,n_veh`。只使用有观测的已结束小时 |
| `04_特征值/features.csv` | 旧版 14 特征表，可选。下文生成新表并显式传入 |

`ts` 是唯一事件键，建议使用统一时区下的 `YYYY-MM-DD HH:MM:SS`。窗口索引从零起算，两端均包含。参考车重以吨为单位且必须为正。若完整数据字段名称、采样率或通道标定不同，先统一映射和单位。新数据或波形更新后，生成一套新的特征缓存。若提供的是连续长记录，先按上游事件匹配流程生成片段及索引。

## 2 安装依赖并提取特征

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r v2/requirements-main.txt

$dataset = "D:\WIM完整数据"
$run = "runs/complete-01"
$cache = "$run/cache"
$base = "$cache/baseline_features.csv"
$wave = "$cache/waveform_features.csv"
$adv = "$cache/advanced_features.csv"
& $py v2/code/wim_pipeline.py extract --dataset $dataset --output $cache --workers 4
```

提取步骤生成重算的 14 特征、两版共享的多通道特征和第二版的扩展特征。原始文件保存在 `$dataset`，新产物写入 `$run`。后续命令复用上面定义的变量。

## 3 运行第一版

依次指定训练、验证、校准的截止日期，日期均包含当天。校准截止日之后的记录组成测试集。以下日期为原实验示例，请换成完整数据的实际日期。按日保留各阶段的时间边界，校准集至少需要 9 条事件。

```powershell
& $py v1/run.py --dataset $dataset --baseline $base --waveforms $wave --output "$run/v1" --cutoffs 2023-10-18 2023-10-21 2023-10-24
```

程序先完成三个模型族的验证选择，再运行测试。结果在 `$run/v1/results` 内，主要表为 `test_metrics.csv`、`compact_test_metrics.csv` 和 `compact_physics_test_metrics.csv`。同目录存放每车预测、消融、区间统计和可加载模型。需要另跑一次时，为 `--output` 选一个新目录。

用第一版轴型辅助模型预测新片段的命令如下。`events.csv` 提供 `ts,file,i0_local,i1_local,speed_kmh,n_axle,axle_type,T_plate_mean,T_air`。小时温度表由本地最近温度观测提供。

```powershell
& $py v1/code/predict.py --model "$run/v1/results/typed_memory_equivariant.joblib" --events events.csv --waveforms "D:\新过车片段" --hourly hourly_temperature.csv --output "$run/v1_future.csv"
```

第一版的紧凑模型可用 `v1/code/predict_features.py` 预测已准备好的特征表，列按保存的模型及 `compact_config.json` 提供，热历史按训练时的因果规则计算。

## 4 运行第二版

以数据末日为终点，生成三折时间前推协议。每折外层测试 7 天，内层验证 3 天。数据日期跨度不足或分布有明显断档时，调整窗口长度或编辑生成的协议。先固定日期，再运行评估。

```powershell
$protocol = "$run/protocol.json"
$results = "$run/v2"
$shared = @("--dataset", $dataset, "--baseline", $base, "--waveforms", $wave, "--advanced", $adv)

& $py v2/code/wim_pipeline.py protocol --labels "$dataset/02_标签与温度/labels.csv" --output $protocol --folds 3 --test-days 7 --inner-days 3
& $py v2/code/wim_pipeline.py validate @shared --protocol $protocol --output "$run/validation.json"
& $py v2/code/run_experiments.py --stage nested @shared --protocol $protocol --output $results
& $py v2/code/forward_inverse.py @shared --protocol $protocol --output $results
```

主实验输出 `pooled_metrics.csv`、`foldN_selected.json`、各折预测和模型。概率反演输出 `forward_pooled_metrics.csv` 及各折明细。若只先跑一折，可向 `run_experiments.py` 传入 `--fold 1`。若运行全部分支，汇总命令可统一生成表格、图和配对温度比较。

```powershell
& $py v2/code/summarize_results.py @shared --protocol $protocol --results $results --output "$run/summary"
```

做未来预测时，可以用最后一折的内层选定配置在全部已标注数据上重新拟合。例如三折温度校准模型如下。原始波形预测事件表在第一版的字段基础上再提供 `pk_col,T_plate_range`，无需提供参考总重或轴重。

```powershell
& $py v2/code/wim_pipeline.py fit @shared --config "$results/fold3_selected.json" --family thermal --output "$run/thermal_future.joblib"
& $py v2/code/predict_raw.py --model "$run/thermal_future.joblib" --events events.csv --waveforms "D:\新过车片段" --output "$run/v2_future.csv"
```

## 5 可选 TabPFN v2 对照及预测

使用单独的 Python 环境，并从发布方获取回归权重。[TabPFN v2 官方权重与许可证](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)

```powershell
py -3.12 -m venv .venv-pfn
$pfn = ".\.venv-pfn\Scripts\python.exe"
& $pfn -m pip install -r v2/requirements-tabpfn.txt

$weights = "$run/tabpfn-v2-regressor-v2_default.ckpt"
Invoke-WebRequest "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor-v2_default.ckpt" -OutFile $weights
$expected = "2AB5A07D5C41DFE6DB9AA7AE106FC6DE898326C2765BE66505A07E2868C10736"
if ((Get-FileHash $weights -Algorithm SHA256).Hash -ne $expected) { throw "TabPFN 权重 SHA256 不一致" }

& $pfn v2/code/run_tabpfn.py @shared --protocol $protocol --model $weights --output "$results/tabpfn" --smoke
& $pfn v2/code/run_tabpfn.py @shared --protocol $protocol --model $weights --output "$results/tabpfn"
& $py v2/code/summarize_results.py @shared --protocol $protocol --results $results --output "$run/summary" --require-all
```

CPU 推理耗时随上下文和测试样本数增加。冒烟模式只检查接口，完整评估使用各折全部事件。此版本维持 10,000 条训练上下文上限。如果完整训练折超过上限，仍可按第 4 节运行全部样本的主实验与概率反演。汇总时省略 `--require-all` 即可保留已完整运行的分支。

用于未来推理的 TabPFN 上下文包含历史训练特征和参考车重，请保存在本地。预测输出包含普通中位数与按 MAPE 加权的有限分位数网格读出。

```powershell
& $pfn v2/code/predict_tabpfn.py build-context @shared --checkpoint $weights --output "$run/pfn_context.npz"
& $pfn v2/code/predict_tabpfn.py predict --context "$run/pfn_context.npz" --checkpoint $weights --events events.csv --raw-waveforms "D:\新过车片段" --output "$run/pfn_future.csv"
```

Built with PriorLabs-TabPFN

## 6 查看结果

MAPE 的单位是百分比，MAE 和 RMSE 的单位是吨。若要判断温度贡献，读取同一批测试事件上有无温度或有无标定的匹配对照。若要直接比较两版精度，应把评价事件和训练信息权限对齐。用于部署的全量重训模型需要后续独立记录来评估。

结果目录包含逐车预测和本地模型。分享代码时请保留本地数据目录及运行结果的忽略规则。
