# 上海骑行 SVI 项目

百度街景全景 × 骑行行为的上海内环研究：从街景图里提取骑行环境感知指标，
并复现 EPB 论文的 MLLM pairwise Elo 评分流程。

本仓库只放**代码、配置和小型报告**。143 GB 街景原图、Python 虚拟环境、
以及 `work/` 下的中间结果都不在版本控制里——详见下方「数据与环境」。

## 仓库结构

```
.
├── shanghai_cycling_infra/          # 主 pipeline（svipipe 包）
│   ├── svipipe/                     # 各阶段实现：audit / snap / views / cv / mllm ...
│   ├── tests/                       # pytest 测试（75 项）
│   ├── configs/                     # inner_ring.yaml、epb_anchors.yaml
│   ├── scripts/windows/             # Windows 环境安装脚本
│   ├── epb_original/                # EPB 论文代码摘录（不含权重/数据）
│   ├── docker/                      # 本地 vLLM 可选后端
│   ├── environment.yml
│   └── README.md                    # pipeline 各阶段完整说明（英文）
├── bikeability_tale_of_two_cities/  # 参考数据：研究范围 gpkg + OSM 路网 parquet
└── reports/inner_ring/              # 已产出的审计报告（第 5 步）
    ├── report.md
    ├── crs_check.csv
    └── coverage.png
```

`shanghai_cycling_infra/README.md` 是 pipeline 的权威文档：阶段说明、运行顺序、
参数覆盖、故障排查都在那里。本文件只讲仓库协作和当前进度。

## 当前进度（2026-11-27）

按工作站执行手册：

| 步骤 | 状态 | 关键结果 |
|---|---|---|
| 0 环境检查 | 完成 | RTX 3070，D 盘空间充足 |
| 1 解压街景 | 完成 | 143,421 张全景（内环 + 3 km buffer） |
| 2 核对 | 完成 | `RESULT: OK`，missing 0 / wrong size 0 |
| 3 安装 pipeline | 完成 | CUDA True，pytest 75 passed |
| 4 自检 | 完成 | `smoke-test --full` ALL PASSED（21 项） |
| 5 质量检查 audit | 完成 | 可用 102,843 / 143,421（71.7%） |

**audit 结论摘要**：重复图像 37,451、重复坐标 3,127、暗图 39；
文件名坐标系判定为 **WGS84**（中位偏移 6.6 m，10 m 内占 55.1%，
显著优于 GCJ-02 的 22.1 m 和 BD-09 的 23.9 m）。详见 `reports/inner_ring/report.md`。

**尚未运行**：`snap`、`orient`、`views`、`cv`、`context`、`mllm`、`aggregate`、`qa`。
按手册要求在这些步骤前停止，等待下一步安排。

## 数据与环境（重要）

以下内容**不在仓库里**，需要在各台机器上单独准备：

- **街景原图**：约 143 GB，工作站在 `D:\baidu_svi\baidu_pano_innerring_3km\`。
  异地副机只看代码和报告时不需要它；要跑 pipeline 则须自行准备一份。
- **Python 环境**：venv 含绝对路径，不能跨机器复制。
  用 `shanghai_cycling_infra/environment.yml` 或 `requirements-gpu.txt` 重建。
  工作站上的环境位于 `D:\xzp\conda_envs\svipipe_final`（基于 Python 3.11.11）。
- **`work/` 中间结果**：各阶段输出，可重算，不进 git。
- **密钥**：`DASHSCOPE_API_KEY` 等只通过环境变量提供，绝不写进文件。

## 两台机器协作（异地）

仓库为私有仓库，通过 SSH 免密码同步：

```bash
# 首次克隆（副机）
git clone git@github.com:pippin-workstation/shanghai-cycling-svi.git

# 日常
git pull          # 副机取最新代码和报告
git add . && git commit -m "说明" && git push   # 任一端改完推送
```

约定：
- 副机只浏览/修改代码和报告；重计算仍在工作站进行。
- 改代码前先 `git pull`，避免两边分叉。
- 大文件（图片、parquet、模型权重）不要 `git add`，`.gitignore` 已排除。

## 快速验证（有环境的机器）

```bash
cd shanghai_cycling_infra
python -m pytest -q
python -m svipipe smoke-test --full -c configs/inner_ring.yaml
```
