# GitHub 上传说明

当前发布范围：源码、配置、文档、40条合成样例及自动检查配置。
本地完整数据、权重、训练输出、压缩包、LaTeX 工作稿、机器配置与缓存由 `.gitignore` 排除，不删除。
原版首页已保存在本地 `docs/LOCAL_WORKFLOW.md`（不上传）。

## 使用现有 Git 仓库

已经初始化本地 `main` 分支；未创建提交、未连接远程、未上传文件。
先检查，再提交：

```sh
git status --short
git add .
git diff --cached --stat
git commit -m "Prepare RobotTransformer source release"
```

然后在 GitHub 创建空仓库，按页面给出的实际地址配置远程：

```sh
git remote add origin <你的仓库地址>
git push -u origin main
```

也可解压 `dist/RobotTransformer-github-source.zip`，将包内文件上传到空仓库；不要把整个本地工作目录拖进去。

## 目录约定

- `examples/data/` 是可提交的小型示例；`data/` 是本地完整数据。
- `outputs/`、`checkpoints/` 及所有 `.pt/.pth/.ckpt` 不提交。
- `docs/reports/` 保留历史研究结论；其中指向本地实验资产的链接在公开仓库中不可访问。
- `Latex/` 与根目录 `figures/` 属于论文工作区，不包含在本次源码上传范围。
- 不使用 `git add -f` 绕过这些规则上传本地实验产物。

## 复核

```sh
python -B scripts/check_public.py
python -B train.py --config configs/quickstart.yaml --experiment baseline
python -B scripts/predict_example.py --constrained
```

完整本地测试与公开检查是不同范围。首次推送后查看 GitHub Actions 结果；本地验证不能替代 Linux CI 的实际运行。
依赖范围见 `requirements.txt`，历史 CPU 环境见 `environment.yml`。本地版本已验证，未声称整个版本范围都已验证。

许可证尚未选定，未擅自添加 MIT/Apache 等授权。
