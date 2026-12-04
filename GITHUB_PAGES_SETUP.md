# GitHub Pages 加密静态版部署指南

按照以下 4 步即可把本项目免费托管到 **GitHub Pages**，实现 **每天交易时段自动更新 4 次 + 全自动模拟买卖 + 密码解锁访问**：

## 1. 创建 GitHub 仓库并上传代码
在 GitHub 新建一个仓库（例如 `bursa-predictor`，公开或私有均可），然后在 `bursa-predictor` 目录执行：
```bash
git init
git add .
git commit -m "init: Bursa Malaysia predictor & GitHub Pages"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<你的仓库名>.git
git push -u origin main
```
> `.gitignore` 已自动排除 `.env` 与 `venv/`，您的本地密码不会上传。

## 2. 设置解锁密码（GitHub Secrets）
打开您的 GitHub 仓库 -> **Settings** -> **Secrets and variables** -> **Actions** -> **New repository secret**：
- Name: `DASHBOARD_PASSWORD`
- Value: `您要设置的网页解锁密码`

## 3. 开启 GitHub Pages
打开仓库 -> **Settings** -> **Pages**：
- **Source**: `Deploy from a branch`
- **Branch**: `main` / `/docs` -> 点击 **Save**

## 4. 触发首次数据生成
打开仓库 -> **Actions** -> 选择 **Bursa Malaysia GitHub Pages 4x Daily Update** -> 点击 **Run workflow**。  
等待约 1 分钟跑完后，打开您的专属网页：
`https://<你的用户名>.github.io/<你的仓库名>/`

输入您在第 2 步设置的密码即可解锁查看！之后每个周一至周五的 `09:30`、`12:30`、`15:00`、`17:15 (MYT)` 都会自动更新并自动记录每日 1 股模拟买卖与盈亏。
