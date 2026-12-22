# sport_ontology

## 本机配置

只为要运行的模块设置环境变量。用密钥管理工具注入凭据，或将配置保存在仓库外、仅属主可读写的文件里。脚本不会自动加载 `.env`。不要把密钥、Cookie、带认证的 URL 或个人请求头写进脚本、提交、命令行参数或日志。

| 模块 | 环境变量与约定 |
| --- | --- |
| 视频、分类实验 | `SPORT_DATA_ROOT` 默认 `~/.local/share/sport_ontology`。视频按领域使用 `videos`、`badminton_videos`、`tennis_videos` 子目录。`DINO_VENV` 默认 `$HOME/envs/dino`。 |
| 代理 | 默认直连。设 `YT_PROXY` 或按顺序用空格分隔的 `YT_PROXY_POOL`（优先）。仅 HTTP 的代理另放 `YT_HTTP_ONLY_PROXIES`。 |
| 可选 Cookie | 第一阶段 `YT_COOKIES_ORIGIN` 指向单个源文件。第二阶段把只读原件放在 `$YT_COOKIE_DIR/origin/`，用 `YT_COOKIE_NAMES` 指定空格分隔的文件名，按顺序与代理池绑定。未指定文件名时匿名运行。 |
| 远程阶段 | 配置 `SPORT_REMOTE_HOST`（SSH 别名或 `user@host`）、`SPORT_REMOTE_ROOT`（远端领域目录的父目录，默认 `/srv/videos`），预先核验并登记 SSH 主机密钥。需要口令的入口只读 `SSHPASS`。`SPORT_FITNESS_PEERS`、`SPORT_BADMINTON_PEERS`、`SPORT_TENNIS_PEERS` 可指定空格分隔的同步 URL，无配置时单机运行。 |
| 文本与书籍 | `DATA_ROOT` 为 muscle_wiki 数据目录；`REVIEW_FILE` 指向审核清单。书籍工具使用 `BOOKS_DIR`，可用 `BOOK_REVIEW_CSV`、`BOOK_OUT_DIR`、`BOOK_ANNOTATIONS` 覆盖打包清单和输出。 |
| 推理 | 两个 GEPA 远端示例需要 `ONEAPI_BASE_URL`、`ONEAPI_API_KEY`、`ONEAPI_CUSTOM_HEADER`（服务要求的 JSON 归因头）。Taxo Judge 从本地用户设置读取端点和令牌，归因头可选。POE 使用 `POE_API_KEY`。 |
| 部署与评测 | `MODEL_DIR`、`ENVS_DIR` 默认 `$HOME/models`、`$HOME/envs`；SGL 安装根目录 `ROOT` 默认为 `$HOME`。可选 `PIP_PROXY`、`GITHUB_PROXY`。评测使用 `BENCH_VIDEO`、`CN100_DIR`，外部抽帧工具测试可指定 `FFBN_PATH`。 |

历史设计文档里的示例路径和 `.invalid` 域名不是部署配置。迁移现有数据时先确认所有根目录和远端目标，尤其是会原地写入或删除文件的步骤。

## 隐私与历史更新

已经公开的凭据须在服务端吊销或轮换，重写 Git 历史不能使它们失效。旧工作副本请先单独保留未提交的业务修改，再重新克隆；不要把旧分支直接合并或推回。提交前检查 `git diff --cached` 和提交邮箱，禁止提交本地代理、会话和工具状态。
