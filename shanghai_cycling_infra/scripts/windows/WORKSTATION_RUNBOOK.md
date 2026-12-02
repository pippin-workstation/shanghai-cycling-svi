# 工作站执行手册（给 WorkBuddy）

本手册写于 2026-11-26，在 Windows 工作站上执行。目标有三个：

1. 把上海内环及其 3 km buffer 的百度全景图从移动硬盘解压到工作站本地盘；
2. 安装街景处理 pipeline（`svipipe`）；
3. 对解压出的图片做第一轮质量检查（`audit`）。

本手册所在的文件夹叫 `_workstation`，位于移动硬盘（TOSHIBA）的 `tongji_data` 文件夹下。下文用 `<硬盘>` 表示硬盘盘符，例如 `E:`。

## 规则（必须遵守）

1. **只运行本手册里写出的命令**，按顺序执行，不跳步，不自行改写。
2. **不修改任何代码、配置或脚本文件。** 遇到报错不要尝试"修复"，停下来报告。
3. **不删除、不移动硬盘上的任何文件。** 硬盘只读；所有输出写到工作站的 `D:` 盘。
4. **不打开、不读取、不上传** 以下内容：`.env` 文件，以及任何文件名含 `key`、`secret`、`password` 的文件。
5. 每一步结束后，按"报告格式"回报。标有 **【停】** 的地方必须等用户回复后再继续。
6. 长任务运行时，每 30 分钟左右汇报一次进度（日志最后几行）。

## 第 0 步：环境检查

在 PowerShell 中运行：

```powershell
cd <硬盘>\tongji_data\_workstation
$PSVersionTable.PSVersion
Get-PSDrive D
conda --version
nvidia-smi
```

需要报告四项：
- PowerShell 版本；
- D 盘剩余空间（需要至少 250 GB：图片 136 GB，加上后续中间结果）；
- conda 是否存在；
- 显卡型号和驱动版本。

如果 D 盘空间不足 250 GB，或者没有 D 盘：**【停】**，报告实际情况，问用户换哪个盘。

## 第 1 步：解压街景图片（不需要 Python）

先跑一个 200 张的小测试：

```powershell
powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Limit 200
```

- **预期**：日志最后一行是 `done: 200 matched, 200 written, 0 already present`。
- **需要报告**：日志里显示的 MB/s。日志在 `D:\baidu_svi\baidu_pano_innerring_3km\extract_log.txt`。

**【停】** 报告测试速度，等用户确认后再继续。

用户确认后，先解压内环（70,424 张，68.5 GB），再解压 buffer（72,997 张，67.9 GB）：

```powershell
powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Zone inner_ring
powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Zone buffer_3km
```

- 中途断了（关机、拔盘、报错）：重新运行**同一条命令**即可，已解压的文件会自动跳过。
- 同一条命令连续失败 2 次：**【停】**，报告错误信息。

## 第 2 步：核对

```powershell
powershell -ExecutionPolicy Bypass -File 02_verify_panos.ps1
```

- **预期**：最后一行是 `RESULT: OK`，`missing: 0, wrong size: 0`。
- 如果是 `RESULT: PROBLEMS`：
  1. 重新运行第 1 步的两条命令一次；
  2. 再运行一次核对；
  3. 仍有问题就 **【停】**，报告 `D:\baidu_svi\baidu_pano_innerring_3km\verify_report.txt` 的全部内容。

## 第 3 步：安装 pipeline

```powershell
powershell -ExecutionPolicy Bypass -File 03_install_code.ps1
```

- 这一步会：
  - 把代码复制到 `D:\tongji\Tongji\`；
  - 建立 conda 环境 `svipipe`，安装 PyTorch（CUDA 12.4）；
  - 跑自动测试。
- 大约需要 20–40 分钟。
- **预期**：输出里有 `CUDA available: True`，测试结果是 `passed`，没有 `failed`。
- 下载很慢或超时（国内网络）：**【停】**，报告卡在哪一步。用户会提供镜像设置。
- `CUDA available: False`：**【停】**，报告 `nvidia-smi` 的输出。

## 第 4 步：自检

```powershell
cd D:\tongji\Tongji\shanghai_cycling_infra
conda activate svipipe
python -m svipipe info -c configs\inner_ring.yaml
python -m svipipe smoke-test --full -c configs\inner_ring.yaml
```

- **预期**：`smoke-test` 最后显示通过。它用合成图片和本地模拟服务器，不花 API 费用。
- 失败：**【停】**，报告最后 40 行输出。

## 第 5 步：质量检查（audit）

```powershell
cd D:\tongji\Tongji\shanghai_cycling_infra
conda activate svipipe
python -m svipipe audit -c configs\inner_ring.yaml
```

- 会逐张读取约 14.3 万张全景的缩略图，检查损坏、全黑、过暗、重复，并判断坐标系。预计 1–3 小时。
- 输出在 `D:\svipipe_work\inner_ring\00_audit\`。
- 完成后报告：
  - 报告文件（`.md`）的全部内容；
  - 各类 flag 的数量；
  - 坐标系判断结果（`crs_check.csv` 的结论）。

**【停】** 到这里结束。不要运行 `snap`、`views`、`cv`、`mllm` 等后续命令，等用户安排。

## 报告格式

每一步完成或停下时，按这个格式回复：

```
步骤：第 N 步 <名称>
状态：完成 / 停下 / 出错
关键结果：<数字、文件路径、日志最后几行>
用时：<分钟>
问题：<没有就写"无">
```
