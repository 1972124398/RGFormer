# GitHub 初始化及首次推送

本 ZIP 包含现行本地 Git 仓库（`.git/`）及 `main` 分支的 v4.1.91 精简基线、恢复整理、EC-92 至 EC-252（现行 v4.1.252）提交。原 EC-91 HEAD 为 `2e4a9c4712c9e384c9180202eaf8b500a85c6a07`；完整旧提交及历史记录仍在原 ZIP，本包不是原历史的快进后继。不包含 GitHub 账号、访问令牌、远程地址、真实工业数据库或模型权重。

## 1. 解压与核对

解压后进入 `RGFormer` 目录，在 PowerShell 中执行：

```powershell
git status
git log -1 --oneline
git branch --show-current
git fsck --full
py -3.11 tools/check_package.py
```

初始分支应为 `main`，工作区应干净。此包在全新目录重新解压核验 Git；须完整保留隐藏 `.git/` 目录。若 `.git/HEAD`、`.git/packed-refs` 和对象仍存在但 Git 报非仓库，先核对 `.git/refs/` 和 `.git/objects/` 是否被解压工具遗漏，勿直接重新初始化覆盖历史。完整 SHA256 核验用于初始施工快照；后续正常修改文件会改变哈希，不应据此阻止开发。持续联调使用：

```powershell
py -3.11 tools/check_package.py --fixtures-only
```

## 2. 建立 GitHub 空仓库

访问 https://github.com/new ，新建名为 `RGFormer` 的仓库。

建议选择 **Private（私有）**，避免公开工业项目技术资料。不要勾选初始化 README、`.gitignore` 或 LICENSE，保持远程仓库为空。授权和可见性由仓库所有者自行决定。本包未代为选择开源许可证。

## 3. 首次推送

请将下列命令中的 `YOUR_USERNAME` 换成 GitHub 用户名或组织名；GitHub 登录使用你本机已有的 Git Credential Manager、SSH 或 GitHub CLI 等授权方式。不要将 token 写入命令、配置文件或仓库。

```powershell
git remote add origin https://github.com/YOUR_USERNAME/RGFormer.git
git push -u origin main
```

如已存在 origin，先检查 `git remote -v`，确认地址后可用 `git remote set-url origin ...` 修改。若远程已有提交，不要直接强制推送；先检查并处理历史差异。

压缩包内的 `.git/` 已包含当前精简基线、恢复整理与后续生产修复提交，通常不需要再次 `git init`。如果原项目已推送到现有远端，请在原工作仓库内合并本包的源码、测试与文档变化并正常提交，不要用新单提交历史强推覆盖。若解压工具遗漏 `.git/`，可在确认所有施工文件已解压后重新初始化：

```powershell
git init -b main
git add .
git commit -m "Initialize RGFormer construction package v4.1.252"
```

后续提交前如尚未设置本地 Git 身份，请以真实名称及 GitHub 认可的邮箱设置 `git config user.name` 和 `git config user.email`。本包初始提交使用不关联用户账号的中性本地作者 `RGFormer Bootstrap <bootstrap@local.invalid>`；没有写入用户级 Git 配置。

## 4. 交给 AI 编程工具

打开本地 `RGFormer` 仓库。以 `AGENTS.md` 为开工入口，技术依据为两份完整规范，执行 `RGFormer_CONSTRUCTION_PLAN_ONE_PASS_v3.1.md`，以 `CONSTRUCTION_CHECKLIST.md` 核对覆盖与验收。施工工具自主安排任务与提交，在重要功能闭环或较大变更时保留可追溯提交，不设固定轮次。不把未实现的网络、未运行的测试或未完成的目标 GPU 验收标记为通过。

## 5. 自动检查与数据保护

GitHub Actions 工作流 `construction-fixtures.yml` 在 push、pull request 或手动触发时运行 Windows + Python 3.11 的施工样例检查，不安装 PyTorch、不执行模型训练、不验证 CUDA。

`.gitignore` 排除了正式数据目录、训练输出、权重、环境和本地配置，但保留随包提供的5组人工联调配对以及 SQLite 索引。实际工业数据建议放在仓库外或根目录 `data/` 下；特别注意任意目录下的真实 `.txt`/`.json` 不会全局忽略，因为工程本身需要这些格式。每次提交前检查 `git status` 和暂存文件，避免误提交数据、模型、密钥或私人路径。

EC-243 后的维护提交保持原版本，EC-245 实际生产修复曾递增至 v4.1.245，当前 EC-252 递增至 v4.1.252；保留输入包的可达提交历史，不恢复精简前的旧 Git 历史对象。GitHub 云端仓库的创建、权限设置、推送及实际 Actions 执行仍由你完成。
