# RAG 服务部署到 Hugging Face Spaces（Docker SDK）

为什么换到 Spaces：Railway 试用档内存小，服务启动时要同时加载 Embedding
模型（`BAAI/bge-small-zh-v1.5`）和 Reranker（`BAAI/bge-reranker-base`）加
torch，`/search` 会把进程拖死、返回 502。Spaces 的免费 CPU 档内存更大，
而且不休眠，适合放这种带模型的检索服务。

> Railway 上的旧服务先不动（`https://rag-practice-production.up.railway.app`），
> 等 Spaces 这边跑通、验证完，再把 Agent 的 `RAG_SERVICE_URL` 切过去。

## 这个分支里有什么

- `Dockerfile`：沿用 Railway 分支的 CPU-only torch 做法，端口改成 **7860**
  （Spaces 的默认端口），启动 `uvicorn service:app --host 0.0.0.0 --port ${PORT:-7860}`
- `README.md`：顶部加了 Spaces 需要的 YAML 配置
  （`sdk: docker`、`app_port: 7860`、`base_path: /health`）
- `.env.example`：端口改成 7860
- `service.py` **没动**：检索逻辑和启动预热（先加载 Reranker）都保留，
  Spaces 内存大，先保留预热，等实测再说

为什么 `base_path` 是 `/health`：这个服务只有 `/health` 和 `/search` 两个
接口，没有首页。设成 `/health` 后，打开 Space 页面直接就能看到
`{"status":"ok","chunks":5}`，不用看到 404。接口地址本身不受影响，
`/search` 照样是 `https://<域名>/search`。

## 操作步骤（在 Hugging Face 网站上做）

### 1. 注册 / 登录 Hugging Face（免费，不用绑卡）

打开 https://huggingface.co ，点右上角 Sign Up 注册一个账号并登录。
记下你的**用户名**，后面域名里要用。

### 2. 新建 Space

1. 打开 https://huggingface.co/new-space
2. **Space name**：填 `rag-practice`（名字自己定，建议和仓库同名）
3. **Select the Space SDK**：选 **Docker**（不要选 Gradio / Streamlit）
4. **Space hardware**：选免费的 **CPU basic**（默认就是这个，不用改）
5. **Visibility**：选 **Public**——公开才能让 Agent 直接调，不用 token。
   域名别对外分享就行，和之前 Railway 的做法一样
6. 点 **Create Space**

建好后会看到一个空 Space，页面上有它的 git 地址：
`https://huggingface.co/spaces/<你的用户名>/rag-practice`

### 3. 把本分支的代码推到 Space 的仓库

Space 本质上就是一个 git 仓库。在你本地的 `rag-practice` 仓库里执行：

```bash
# 先切到本分支，确认代码是最新的
git checkout deploy/hf-spaces
git pull

# 把 Space 加为一个远程仓库（<你的用户名> 和 <空间名> 换成你自己的）
git remote add hf https://huggingface.co/spaces/<你的用户名>/rag-practice

# 推上去。注意：Space 的默认分支叫 main，这里是把本分支推成它的 main
git push hf deploy/hf-spaces:main
```

推送时会弹 Hugging Face 的登录（用户名 + token）：token 在
https://huggingface.co/settings/tokens 新建一个，权限选 `write`，
只给这一次推送用。

不想用命令行也可以：在 Space 页面点 **Files → Add file → Upload files**，
把本分支的文件（`service.py`、`rag/`、`corpus/`、`requirements.txt`、
`Dockerfile`、`README.md`、`.env.example`）传上去。但文件多，命令行更稳。

### 4. 等构建完成

推送后 Space 会自动开始构建（页面顶部状态从 `Building` 变成 `Running`）。
第一次构建要装 torch 和下载两个模型，**十几分钟是正常的**，不用急。
可以在 Space 页面的 **Logs** 里看进度，看到 `Application startup complete`
就说明启动好了。

如果构建失败，先看 Logs 里最后一行报错；常见原因是网络超时，重试一次
（在 Space 页面点右上角菜单 → **Restart this Space**）一般就能过。

### 5. 拿到域名并验证

域名格式是：

```
https://<你的用户名>-<空间名>.hf.space
```

例如用户名是 `yanghao20031024`、空间名是 `rag-practice`，域名就是：

```
https://yanghao20031024-rag-practice.hf.space
```

验证（把域名换成你自己的）：

```bash
# 健康检查，应返回 {"status":"ok","chunks":5}
curl https://<你的用户名>-<空间名>.hf.space/health

# 检索，应返回带标题和分数的结果
curl -X POST https://<你的用户名>-<空间名>.hf.space/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"系统同步失败怎么办","top_k":2}'
```

两个都通，就说明 Spaces 上的 RAG 跑起来了。

## 跑通之后

1. 把域名发给 Muse，Muse 会把 `enterprise-agent` 的 `RAG_SERVICE_URL`
   默认值改成新域名（`https://<你的用户名>-<空间名>.hf.space`），
   再测一次 `/diagnose`，看 `query_knowledge` 能不能成功返回知识库引用。
2. 确认新域名工作正常后，再去 Railway 上把旧的 `rag-practice` 服务停掉，
   省试用额度。

## 注意事项

- Space 选 Public 后，任何人拿到域名都能调 `/search`（服务本身没有鉴权），
  所以域名只给 Agent 用，不要发到公开的地方。
- 免费 CPU 档不休眠，但第一次 `/search` 仍可能慢（模型刚加载完），多等一会儿。
- 以后想更新知识库（改 `corpus/manual.md`）或改代码：改完推到本分支，
  再 `git push hf deploy/hf-spaces:main` 一次，Space 会自动重新构建。
