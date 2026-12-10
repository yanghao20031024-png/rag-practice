# RAG 检索服务部署说明

这个服务只做一件事：把 `corpus/manual.md` 的检索暴露成 HTTP 接口，
供 `enterprise-agent` 的第 4 个工具 `query_knowledge` 调用。

- `GET /health`：返回 `{"status":"ok","chunks":N}`
- `POST /search`：入参 `{"query": "...", "top_k": 2}`，返回带分数的候选条目

## 本地运行

```bash
# 在 rag-practice 目录下
python -m uvicorn service:app --host 0.0.0.0 --port 8001
```

验证：

```bash
curl http://127.0.0.1:8001/health
curl -X POST http://127.0.0.1:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "订单提交失败", "top_k": 2}'
```

注意：
- 首次启动会加载 BGE Embedding 和 Reranker 模型，需要十几秒到几十秒，
  启动时已做整链路预热，第一个真实请求不用再等模型加载。
- `--host 0.0.0.0` 是为了让同一台机器之外的调用方也能访问；
  只写 `127.0.0.1` 的话，换台电脑、换个容器就调不通了。
- 端口可用环境变量 `PORT` 覆盖，默认 8001。

## 部署到 Railway（推荐，不用自己买服务器）

1. 打开 Railway，New Project → Deploy from GitHub repo，选 `yanghao20031024-png/rag-practice`
2. 分支选 `deploy/rag-service`（不要直接用 master，等这个分支验证通过再合并）
3. Railway 会自动识别 `Dockerfile` 构建；如果它问构建方式，选 Dockerfile
4. Variables 里确认 `PORT`：Railway 会自动注入，不用手动设；如果没有，手动加 `PORT=8001`
5. 等构建变成 deployed，点 Settings → Networking → Generate Domain，拿到公开域名，
   例如 `https://rag-xxx.up.railway.app`
6. 验证公开域名：
   ```bash
   curl https://rag-xxx.up.railway.app/health
   ```
7. 把公开域名告诉 Muse（或自己配）：在 `enterprise-agent` 那边把
   `RAG_SERVICE_URL` 设成这个公开域名，不要再用 `http://127.0.0.1:8001`。
   改完重启 Agent，再调一次 `/diagnose`，报告里出现真实的 `cited_ids` 才算通。

## 部署后还不是“上线”

- 这个服务目前没有鉴权，任何人拿到域名都能调 `/search`。先不要公开域名，
  只给 Agent 用；后续要加鉴权（例如一个简单的共享密钥）再考虑公开。
- 目前只做检索，不走分数门控和生成：低分结果也会返回，是否采信由 Agent 端判断。
- 镜像较大（CPU 版 torch + BGE 模型），Railway 首次构建需要几分钟，属正常现象。
