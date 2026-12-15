# wechat-twin-agent

面向 Windows 桌面微信 4.x（已在微信 `4.2.0.13` 深色/浅色模式实测）的 **高可靠、防封、拟人 AI 数字分身副驾驶系统（v2）**。

> **全局安全锁与双锁控制声明**：系统代码将运行模式硬锁定为 `mode: "copilot"`（副驾驶默认草稿审核模式），绝不向非白名单好友、群聊、公众号或系统会话发送消息；不注入微信内存、不逆向协议、不自动开启 Windows 讲述人。若需为个别亲密好友开启有限自动发送，必须**同时满足双锁条件**：`.env` 显式配置 `ALLOW_AUTO_SEND=true` **且** `config/contacts.yaml` 中该好友显式配置 `auto_send: true`，并且未触发 Web 控制台「全局急停」。

---

## 一、 v2 核心架构与升级特性

### 1. 本地 Web Copilot 控制台（`127.0.0.1:8765`）
内置零外部依赖、纯 Python 标准库 `ThreadingHTTPServer` + 单文件原生 HTML5/CSS/Vanilla JS 控制台（[web_panel.py](src/web_panel.py)），严格强制绑定本地回环地址 `127.0.0.1`（拒绝/拦截 `0.0.0.0`）：
- **待审核草稿流**：实时展示防抖合成后的好友来信、AI 决策理由与拟发梗图，支持**直接在线改稿**并点击「批准并发送」、带指引「重新生成」（如「语气更随意」「简短点」）或「丢弃」。
- **人工接管队列**：集中展示触发 L1/L2 或特殊消息熔断的会话，支持一键「解除暂停并标记已处理」（含 UTF-8 中文联系人名 REST 路径安全解码）。
- **自动回话与键鼠空闲保护实时开关**：控制台顶部提供一键切换 **「自动回话(免审批)」** 与 **「键鼠8s保护」** 开关，并支持按联系人单独开启/关闭免审批自动回复（实时写入 SQLite `system_state`，重启继续生效），同时保留「全局急停」随时一键退回人工审核。
- **运行时健康面板**：线程安全读取微信窗口 `HWND`、窗口尺寸、可见与遮挡状态、用户键鼠空闲秒数及最近扫描时间。

### 2. Win32 与纯视觉适配器 v2 稳定性升级（[visual_adapter.py](src/visual_adapter.py)）
- **键鼠空闲保护（Idle Guard）**：通过 Win32 `GetLastInputInfo`（处理 32 位 `DWORD` 溢出回绕）判断用户键鼠空闲时长（默认 `idle_guard_seconds: 8.0`）。用户活跃时轮询绝不抢焦点或盲点会话，自动外发抛出 `UserBusyDeferredError` 延后转草稿；人工在 Web 控制台点击「批准并发送」（`copilot_approved=True`）则放行并执行完整三重核验。
- **剪贴板备份与 0.3s 还原 + 物理「发送」按钮识别**：通过 `Ctrl+V` 写入带 `CF_LOCALE(zh-CN)` 编码的文本或图片后，优先识别并点击输入区右下角「发送」按钮（兼容 `Enter` 与 `Ctrl+Enter` 快捷键设置，且使用 `SendInput` 硬件扫描码兜底），在 `try ... finally` 中等待 `0.3s` 后可靠还原剪贴板。
- **右侧己方头像锚点 + 居中时间戳/系统条过滤**：新增 `find_last_my_right_avatar_bottom` 结合绿气泡底边，即使我方上一条发送的是无绿气泡的纯图片/表情包也能准确截断，杜绝重复读取；自动过滤 `HH:MM`、`昨天 HH:MM`、`星期三`、`11月20日`、`撤回了一条消息`、`拍了拍`、`以上是打招呼的内容` 等居中提示条。
- **窗口可见性与遮挡校验（`DWMWA_CLOAKED` 过滤）**：通过 `DwmGetWindowAttribute(DWMWA_CLOAKED)` 过滤 Windows 11 隐藏 UWP 幽灵窗口，并忽略 `WS_EX_TRANSPARENT` 或低透明度 `WS_EX_LAYERED` 浮层，仅在真实实体窗口遮挡 `>= 70%` 或窗口尺寸异常时中止点击并抛出 `WindowOccludedError`。
- **安全停泊会话（Park Session）与目标会话切回**：读写白名单会话后自动切回 `park_session`（默认 `文件传输助手`）并刷新历史基线，保证新消息红点触发；Web 批准/自动发送前若停留在停泊会话，先在可见置顶槽位切回目标好友再执行三重 OCR 核验。
- **分段发送途中打断与重入防抖（`send_segments`）**：逐句拟人发送时在句间延迟后截取聊天区底部图像比对差分；若检测到好友突然插话，立即中止剩余句子发送，将已发部分记录为已发送并把好友新消息重新注入 `TwinAgent` 防抖队列。

### 3. 记忆演进、特殊消息路由与并发隔离
- **改稿反馈 Few-Shot 进化（`style_feedback`）**：在 Web 控制台修改并批准发送后，自动通过 `redact_sensitive_text` 脱敏并按联系人隔离存入 `style_feedback` 表；后续生成草稿时注入该联系人最近 5 条真实改稿样本作为最高权重 Few-Shot（[memory.py](src/memory.py)、[prompt_builder.py](src/prompt_builder.py)）。
- **异步后台事实提炼**：每累积 `fact_extract_trigger_turns`（默认 `6`）轮有效对话，通过 `ThreadPoolExecutor` 在后台异步调用 `LLMClient.extract_facts`（离线 `MockLLM` 零联网自动降级）去重并脱敏提炼长期事实卡片；SQLite 采用每线程独立连接 + `timeout >= 10s` + WAL + `RLock` 写串行，避免多线程锁库（[db.py](src/db.py)）。
- **特殊消息路由（[guardrail.py](src/guardrail.py)）**：`语音通话`、`视频通话`、`[文件]`、`[位置]`、`[视频号]` 自动触发 `handoff` 转人工并暂停该联系人；纯 `[语音]` 严禁模型脑补内容，默认按 `voice_policy: "ask_followup"` 极简追问对方打字（或按联系人配置 `voice_policy: "handoff"` 转人工）。

---

## 二、 项目目录结构

```text
wechat-twin-agent/
├── 1_check_env.bat             # 一键环境诊断 + 生成 logs/debug_regions.png（纯ASCII+CRLF）
├── 2_run_simulate.bat          # 一键离线全链路端到端模拟测试
├── 3_start_copilot.bat         # 启动桌面副驾驶监听循环（含 Web 控制台）
├── 4_start_dashboard.bat       # 一键启动桌面副驾驶与本地 Web Copilot 控制台（http://127.0.0.1:8765）
├── .env                        # 本地运行环境变量（LLM/视觉模型配置、ALLOW_AUTO_SEND 双锁、WEB_PANEL_PORT）
├── .env.example                # 环境变量模板
├── requirements.txt            # Python 依赖清单
├── pytest.ini                  # Pytest 配置
├── config/
│   ├── settings.yaml           # 全局参数（web_panel、idle_guard、park_session、防抖、限流、L1/特殊消息规则）
│   ├── contacts.yaml           # 好友白名单示例（enabled、auto_send 双锁、voice_policy）
│   ├── *.local.yaml            # 可选个人本地覆写（settings/contacts.local.yaml，已 gitignore 防泄密）
│   └── visual_layout.yaml      # 微信 4.2 相对坐标比例与红点/绿气泡/右头像/分段打断阈值
├── data/
│   ├── raw/sample_friend.txt   # 脱敏聊天记录示例（用于蒸馏脚本验证）
│   ├── profiles/阿哲.yaml      # 已蒸馏生成的示例好友风格卡
│   └── memes/                  # 本地表情包索引 index.yaml 与示例图片
├── logs/                       # 本地诊断日志、区域标注图 debug_regions.png 与模拟报告（已 gitignore）
├── src/
│   ├── config.py               # 配置加载、mode="copilot" 硬锁、双锁 can_auto_send 与回环地址校验
│   ├── db.py                   # 线程隔离 SQLite（WAL/超时>=10s、style_feedback、草稿状态机、system_state）
│   ├── debounce.py             # 每联系人独立防抖聚合器
│   ├── guardrail.py            # 自身过滤、L1硬拦截、特殊消息路由、结束语停火、限流与转人工
│   ├── llm_client.py           # OpenAI兼容接口调用、JSON自动修复、事实提炼与 MockLLM 兜底
│   ├── main.py                 # 主编排器 TwinAgent（--copilot 监听 / --simulate 模拟 / --no-web / --port）
│   ├── memory.py               # 双轨记忆管理、style_feedback 注入与异步线程事实提炼
│   ├── notifier.py             # Windows 桌面告警与日志回退
│   ├── privacy.py              # 正则脱敏（手机号/身份证/银行卡/金额）
│   ├── prompt_builder.py       # 去AI味语风约束、style_feedback 高权重样本与纯语音防脑补规则
│   ├── vision.py               # 多模态识图降级与本地梗图匹配
│   ├── visual_adapter.py       # 纯视觉适配器（Idle Guard、剪贴板还原、右头像锚点、DWMWA_CLOAKED、停泊、分段打断）
│   ├── web_panel.py            # 本地 127.0.0.1 ThreadingHTTPServer REST API 与静态前端宿主
│   ├── web_ui/                 # 解耦前端静态目录（支持 F5 热重载）
│   │   ├── index.html          # 单文件控制台界面（可独立替换/美化）
│   │   └── FRONTEND_PROMPT.md  # 给其他 AI 重写高颜值科技风前端的提示词与 API 契约
│   ├── wechat_adapter.py       # pyweixin UIA 备选适配器、异常类型与传输协议定义
│   └── tools/
│       ├── check_env.py        # 视觉/OCR 探活、debug_regions 生成与文件传输助手自检
│       └── distill_style.py    # 微信复制文本(.txt)/.jsonl 脱敏并蒸馏风格卡 YAML
├── tests/                      # 单元、并发、视觉 v2、记忆路由与 Web API / 双锁测试集
└── vendor/pywechat/            # 可选：上游 pyweixin 源码（如需切换 pyweixin 适配器时克隆到此处，默认已 gitignore）
```

---

## 三、 环境安装

要求 Windows 10/11 + Python 3.10+（当前实测 `.venv` 为 Python `3.14.6`）。

```bat
git clone https://github.com/yuiodz/any-ai-link-wechat.git
cd /d any-ai-link-wechat
python -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt
copy .env.example .env
```

> 根目录提供的 `1_check_env.bat`、`2_run_simulate.bat`、`3_start_copilot.bat`、`4_start_dashboard.bat` 均为纯 ASCII + `CRLF` 格式并已配置 `chcp 65001 >nul` 与含空格路径引号保护，可直接双击使用。

---

## 四、 完整端到端使用流程

### 第 1 步：真机视觉区域校准与（可选）文件传输助手发送自检
1. 打开电脑端微信并登录，确保**主窗口在屏幕可见**（不要最小化到托盘，且完整处于显示器可视范围内）。
2. 在微信内切到 **「文件传输助手」** 对话窗口。
3. 双击 `1_check_env.bat`，或执行：
   ```bat
   ".venv\Scripts\python.exe" -m src.tools.check_env --dump-regions --self-test
   ```
4. 检查 `logs/check_env.log` 与 `logs/debug_regions.png` 确认各区域贴合窗口；如有微偏可调整 [config/visual_layout.yaml](config/visual_layout.yaml)。

### 第 2 步：配置大模型、双锁开关与控制台端口（`.env`）
若 `.env` 中的 `LLM_API_KEY` 为空，系统会自动启用 `MockLLMClient` 跑通全流程与测试。参考 [.env.example](.env.example)：

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=你的真实APIKey
LLM_MODEL=deepseek-chat
VISION_MODEL=
TWIN_MODE=copilot
ALLOW_AUTO_SEND=false
WEB_PANEL_PORT=8765
```

### 第 3 步：微信置顶目标好友并蒸馏个人风格卡
1. 在微信左侧会话栏中，将你想试用分身的 **1~5 位好友右键「置顶」**（建议同时置顶「文件传输助手」作为安全停泊会话）。
2. 将脱敏/导出的聊天记录保存为 `data/raw/{好友备注}.txt` 并执行蒸馏（支持桌面端复制出的「昵称 + `YYYY年MM月DD日 HH:MM`」两行头格式，可用 `--self-name` 指定己方微信昵称）：
   ```bat
   ".venv\Scripts\python.exe" -m src.tools.distill_style --input "data/raw/好友备注.txt" --contact "好友备注" --self-name "你的微信昵称"
   ```

### 第 4 步：配置白名单与双锁（`config/contacts.yaml` / `config/*.local.yaml`）
> **隐私隔离提示**：强烈建议把包含个人昵称与真实好友名单的配置写在 **`config/settings.local.yaml`** 与 **`config/contacts.local.yaml`**（均已加入 `.gitignore`，系统启动时会自动与主配置合并），避免误将个人信息提交到 GitHub。

```yaml
# config/contacts.local.yaml 示例
contacts:
  好友备注:
    enabled: true
    pinned: true
    auto_send: false        # 默认 false（仅生成草稿）；仅当 .env ALLOW_AUTO_SEND=true 且此处为 true 时才自动发送
    voice_policy: ""        # 留空继承 guardrail.voice_policy；可选 "ask_followup" | "handoff"
    relationship: "好友关系说明"
    profile: "好友备注.yaml"
    debounce_seconds: 10.0
    allow_meme: true
    notes: "补充习惯说明"
```

### 第 5 步：运行离线端到端全链路模拟验收
双击 `2_run_simulate.bat`（或执行 `".venv\Scripts\python.exe" -m src.main --simulate`），确认输出与 `logs/simulation_report.log` 中 `真实消息外发数=0`。

### 第 6 步：启动 Web Copilot 控制台与实时监听
保持微信窗口桌面可见，双击 `4_start_dashboard.bat`（或执行 `".venv\Scripts\python.exe" -m src.main --copilot`）：
- 浏览器访问 `http://127.0.0.1:8765` 打开本地 Copilot 控制台，实时审阅、改稿、批准发送或触发「全局急停」。
- 如需纯命令行不启动 Web 服务，可加 `--no-web` 参数；如需临时指定监听端口，可加 `--port 8766`（仍强制绑定 `127.0.0.1`）。

---

## 五、 常用 CLI 命令速查

| 用途 | 命令（在 `wechat-twin-agent` 目录执行） |
| :--- | :--- |
| 运行全部单元测试 | `".venv\Scripts\python.exe" -m pytest` |
| 环境诊断与生成区域校准图 | `".venv\Scripts\python.exe" -m src.tools.check_env --dump-regions` |
| 文件传输助手单次发送自检 | `".venv\Scripts\python.exe" -m src.tools.check_env --dump-regions --self-test` |
| 输出纯 JSON 诊断报告 | `".venv\Scripts\python.exe" -m src.tools.check_env --json` |
| 从聊天记录蒸馏风格卡 | `".venv\Scripts\python.exe" -m src.tools.distill_style --input "data/raw/sample_friend.txt" --contact "阿哲"` |
| 离线 4 场景全链路模拟 | `".venv\Scripts\python.exe" -m src.main --simulate` |
| 启动副驾驶 + Web 控制台 | `".venv\Scripts\python.exe" -m src.main --copilot`（可选 `--port 8765` / `--no-web` / `--max-cycles 5`） |
