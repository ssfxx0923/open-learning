# Open-Learning

输入一个方向（如「量化投资系统」），自动制定调研计划 → 全网爬取（网页/CSDN/博客园/知乎、GitHub/谷歌学术、B站/YouTube 字幕）→ 清洗去重 → LLM 总结成结构化报告 → 向量化存入「按方向分库」的本地知识库 → 之后可对该知识库做问答检索。

目标：在不熟悉的领域做 vibe coding 时，快速获得该方向的**灵感 / 避坑指南 / 行业规范**。

## 安装

```bash
conda activate ./.venv          # 已创建的 Python 3.12 环境
pip install -e .
playwright install chromium     # crawl4ai 抓网页需要
cp .env.example .env            # 填入 API key
```

## 使用

```bash
# 调研一个方向（建库 + 生成报告）
openlearning research "量化投资系统" --sources web,github,video

# 对方向知识库提问
openlearning query "量化投资系统" "回测框架怎么选，常见坑有哪些"

# 管理
openlearning list               # 列出已有方向库
openlearning status "量化投资系统"   # 查看各阶段进度
openlearning rebuild "量化投资系统" --stage summarize   # 重跑某阶段
```

## 架构

见 `src/openlearning/`：`pipeline/`（planner → search → collectors → clean → summarize → store）与 `rag/`（检索问答）。设计文档见提交时的 plan 文件。
