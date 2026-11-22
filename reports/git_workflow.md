# 本项目的 Git 入门与日常流程

Git 的基本流程是：**工作区改文件 → `git add` 放入暂存区 → `git commit` 保存一次快照**。分支是不同的快照演进路线；远端仓库是可选的共享副本。`git diff` 看工作区尚未暂存的改动，`git diff --cached` 看下一次提交将包含什么。

## 1. Git 管什么

这个实验项目适合把 `src/`、`scripts/`、`configs/`、`README.md`、`reports/`、小型 `manifests/` 和每阶段的 `metrics.json`/`summary.json` 摘要放进 Git。模型、原始 Parquet、Conda 环境、缓存、训练权重、逐题预测和下载的上游仓库保留在本机；固定 revision、SHA256 与环境版本清单用于追溯资源。一次性下载和验收脚本已清理。

`.gitignore` 已覆盖这些大目录与常见凭据。它只影响**尚未跟踪**的文件：如果某个大文件已经进了 Git，随后加入忽略规则不会自动将它移出历史。不要在第一次提交时运行 `git add -f .`。

## 2. 初始化前先检查

在项目根目录执行：

```bash
pwd
git status
ls -la .git
```

目前本工作环境的 `.git/` 是空的只读占位目录，因此 `git status` 会报告“not a git repository”。在你自己的终端中，先确认 `.git/` 确实为空、没有需要保留的仓库历史；若看到的也是空目录，可用 `rmdir .git` 删除这个**空目录**，再执行 `git init`。`rmdir` 遇到非空目录会失败；**不要对含有真实仓库历史的 `.git/` 执行递归删除**。如果占位目录受权限保护，则需由有权限的维护者处理。

清除这个占位问题后，普通初始化步骤是：

```bash
cd /data/lzg/llm-practise
git init
git status --short
git add .gitignore README.md configs src scripts reports manifests results datasets/processed/visualmath/README.md datasets/images/visualmath/README.md models/adapters/visualmath/README.md outputs
git diff --cached --stat
git diff --cached --name-only
git commit -m "chore: record lab setup and VisualMath resource audit"
git branch -M main
```

`git add` 后要先看暂存清单。预期不应出现 `models/Qwen*`、`datasets/raw/`、`envs/`、`.cache/`、`repos/` 或 `manifests/source_archives/`。如果发现意外的大文件，用 `git restore --staged 路径` 撤回暂存，修正 `.gitignore` 后再提交。第一次提交前可用 `git config --get user.name` 和 `git config --get user.email` 检查署名；没有设置时再用 `git config --local user.name "你的名字"`、`git config --local user.email "你的邮箱"` 设置，仅作用于本仓库。

## 3. 一次实验对应什么 Git 记录

建议每个可复现的变更单独提交，例如“数据映射及泄漏检查”、“Qwen3-VL 基线评测协议”、“手写 SFT loss”、“GRPO 奖励函数”。每次运行把下面这些信息写到实验结果元数据：

- `git rev-parse HEAD`：实验代码的准确提交。
- 模型/数据 revision：`manifests/visualmath_huggingface.json`。
- 环境包版本：`manifests/visualmath-cu124-pip-freeze.txt`。
- 配置、数据映射和排除清单的路径或 SHA256；随机种子、GPU 和命令行。
- 对应的输出目录；大权重和原始预测可保留在磁盘，不必进 Git。

这样 Git 负责“代码和实验定义的版本”，资源清单负责“外部大文件的版本”。如果将来必须共享模型权重，可另行规划对象存储或 Git LFS；不要直接把几十 GB 权重塞进普通 Git 历史。

## 4. 日常最小循环

```bash
git status --short                 # 看修改了什么
git diff                           # 看尚未暂存的改动
git add src/visualmath configs/visualmath
git diff --cached                  # 检查即将提交的内容
git commit -m "feat: add visual math SFT data conversion"
git log --oneline -5               # 看最近提交
```

开始探索性实验可建分支：`git switch -c experiment/sft-4b-lora`。改动确认后再合并到 `main`。`git restore 文件` 会丢弃该文件**未提交的修改**，先用 `git diff` 看清楚；`git restore --staged 文件` 只撤回暂存，不删除工作区改动。不要用 `git reset --hard` 清理实验目录。

## 5. 远端仓库

先在本地形成一个干净的首个提交，再决定是否推到 GitHub/GitLab。创建空远端仓库后，用它提供的地址执行：

```bash
git remote add origin <你的仓库地址>
git push -u origin main
```

推送前再检查 `git status --short`、`git diff --cached --stat` 和是否误跟踪凭据。远端仓库只会收到 Git 跟踪的内容，不会自动获得本机忽略的模型、数据或 Conda 环境。
