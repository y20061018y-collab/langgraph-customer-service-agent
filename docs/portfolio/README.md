# 作品集展示材料 · 本地审阅包

日期：2026-10-31。案例定位：电商售后与工单工作台，工程演示、模拟订单。材料验收后，已导入 `D:\Workspace\作品集网站` 的本地中英文案例；本目录保留原审阅包，没有推送仓库或新增公网部署。

更新后的作品集入口：[中文案例](http://127.0.0.1:3300/zh/projects/customer-service-agent)、[英文案例](http://127.0.0.1:3300/en/projects/customer-service-agent)。导入回执、备份与站点验证记录位于作品集项目的 `docs/customer-service-update/`。

## 查看成品

```powershell
python -m http.server 18766 --bind 127.0.0.1 --directory docs/portfolio
```

打开 <http://127.0.0.1:18766/>。页面没有外部字体或运行依赖；视频和截图使用本地相对路径。

| 文件 | 内容 |
| --- | --- |
| `index.html` | 面向客户的本地案例预览页，整合业务说明、截图、视频、验证与限制 |
| `case-study.zh-CN.md` | 可供作品集后台使用的中文详案与卡片文案 |
| `assets/workspace-desktop.png` | 真实桌面工作台截图，1440 × 1000 |
| `assets/ticket-pending.png` | 录制前的待处理演示工单 |
| `assets/ticket-completed.png` | 真实数据库中的已完成工单和处理记录 |
| `assets/workspace-mobile.png`、`assets/ticket-mobile.png` | 手机端实际页面截图 |
| [ticket-workflow.mp4](https://github.com/y20061018y-collab/langgraph-customer-service-agent/releases/download/portfolio-assets/ticket-workflow.mp4)（Release 资产） | 48.6 秒静音工单流程实录，1920 × 1080、H.264、30 fps |
| [ai-ticket-workflow.mp4](https://github.com/y20061018y-collab/langgraph-customer-service-agent/releases/download/portfolio-assets/ai-ticket-workflow.mp4)（Release 资产） | 新增 94.6 秒真实本地千问、订单查询、明确建单及人工处理实录；案例页当前主视频 |
| `screenshots.json` | 截图的页面来源、时间和 SHA-256 |
| `recording-evidence.json` | 录制步骤、两次真实 PATCH 结果、刷新验证和视频 SHA-256 |
| `ai-recording-evidence.json`、`ollama-live-checks.json` | 新增真实模型录制轨迹、工具/编号一致性检查与人工审阅限制 |
| `verification.json`、`REVIEW.md` | 自动检查结果与人工画面审阅记录 |

## 运行模式与证据边界

- 截图来自本机实际服务，工单来自第二阶段建立的独立演示 PostgreSQL 数据库。没有用图片重建网页，没有为截图伪造接口响应。
- 视频通过真实浏览器操作列表和详情页，并真实写入两条状态变更记录；刷新后确认三条记录（创建、开始处理、完成）仍然存在。客户反馈、承运方联系和签收结论都是模拟业务场景，不代表真实客户或实际物流操作。
- 原 48.6 秒人工工单视频没有调用对话模型；新增 94.6 秒视频使用真实本地 `qwen3:8b`，没有脚本化回复或伪造接口。画面顶部持续标明运行范围；顶部步骤说明属于录制辅助标注，不属于产品功能。
- 最初的 `deepseek-flash` 服务返回 `402 Insufficient Balance`。用户随后授权改用已安装的 Ollama 千问，目前选用 `qwen3:8b`、开启思考（`low`），14B 因本次加载内存分配失败未选用。
- 新视频先查询正常订单 12345，再明确申请订单 9527 的工单；第二条示例请求限定“回复仅包含工具返回的工单号和状态”。模型实际返回编号 10，人工随后处理完成并刷新核实记录。不能把这段受限示例视为自由问法可靠性证明。
- 8B 自由问法测试仍出现无依据时限建议；此前还出现主动建单和编造编号。失败样本和不合格录屏保留并明确标记，不作为成功成片。过程和限制见 [本地千问验证](../ollama-validation.md)。
- 知识库已使用实际 embedding 接口完成建库：13 篇文档、13 个片段，配置 `embedding-3`。这不等于已经验证新一轮真实模型问答效果。
- 第二阶段的 32 项原有回归、11 项 Markdown、15 项客服浏览器、10 项数据库检查和工单浏览器验证按各自范围引用，没有重新计算为真实模型通过率。

## 重新截图与录制

浏览器脚本需要已有 Playwright 和 Chromium；可指定 `--playwright-module <模块入口>`，以及 `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`。没有向全局 Python 安装依赖。

```powershell
node scripts/capture_portfolio.js --base-url http://127.0.0.1:18000

# 仅使用可以完成的待处理演示工单，录制会真实更新其状态。
$env:PORTFOLIO_TICKET_ID = '<待处理演示工单号>'
$env:FFMPEG_PATH = '<已有完整 FFmpeg 的可执行文件>'
node scripts/record_portfolio.js --base-url http://127.0.0.1:18000

# 新增：调用真实本地千问查询并创建一张新演示工单，再完成人工处理。
node scripts/record_portfolio.js --with-ai --base-url http://127.0.0.1:18000

node scripts/verify_portfolio.js --base-url http://127.0.0.1:18766
```

截图脚本需要至少一张待处理和一张已完成工单；录制后原工单已完成，下一次需另选待处理演示工单。原始 WebM 留在系统临时目录，交付 MP4 和审阅图保存在此目录下。重新生成文件会改变其摘要。

## 当前录制范围与后续路线

真实千问的普通订单查询、明确申请工单及人工处理已录制。单独的政策问答与异常查询不建单片段未进入成片；完整路线仍见 [新版演示脚本](../demo-script.md)。当前保留模型质量限制，不把成功录制扩展成完整准确率证明。

本地审阅包验收后，已按确认的素材和文案更新作品集中的客服案例，保留原发布状态并标注模拟订单。五张截图登记到既有媒体库，新视频按关联案例发布状态提供读取。原素材保留，MOSS 与 NOVAEDGE 案例记录未改动。
