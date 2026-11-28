# wechat-twin-agent

面向 Windows 桌面微信 4.x（已在微信 `4.2.0.13` 深色/浅色模式实测）的 **高可靠、防封、拟人 AI 数字分身副驾驶系统**。

> **全局安全锁声明**：系统代码与默认配置将运行模式硬锁定为 `mode: "copilot"`（副驾驶只读/草稿模式）。程序仅读取白名单好友消息并生成回复草稿或人工接管告警，**绝不向真实好友、群聊、公众号自动发送消息**；不注入微信内存、不逆向协议、不自动开启 Windows 讲述人。

---

## 一、 核心架构与适配器选型

### 1. 为什么默认采用纯视觉方案（`VisualWeChatAdapter`）
实机测试确认 Windows 微信 `4.2.0.13`（`Qt51514QWindowIcon` / `MMUIRenderSubWindowHW`）不会向 Windows UI Automation 暴露内部聊天控件树，因此已停用强依赖 UIA 的旧方案作为主链路，默认切换为 **纯视觉 + 本地离线 OCR 适配器**（[visual_adapter.py](src/visual_adapter.py)），同时保留 `vendor/pywechat`（`pyweixin`）作为备选：

- **无侵入截图与定位**：通过 Win32 API 定位可见微信主窗口（支持多屏与 Per-Monitor DPI 感知）并使用 `mss` 截屏，按窗口宽高相对比例映射界面区域（[visual_layout.yaml](config/visual_layout.yaml)）。
- **空闲零成本扫描**：每轮仅对左侧前 5 个置顶会话槽位扫描微信未读红点像素（精确匹配 `#FA5151` 徽标，过滤彩色头像干扰），并对右侧聊天区做轻量图像均值差分；无新变化时不调用 OCR 与大模型。
- **红点槽位白名单前置校验**：检测到置顶槽位有未读红点后，先对当前槽位做本地 `RapidOCR` 识别；**仅当匹配 `config/contacts.yaml` 中已启用好友时才会点击打开**，绝不误点群聊、公众号或非白名单联系人，也不会消掉对方未读红点。
- **气泡级读写边界与三重安全防线**：
  1. **多选态遮挡拦截**：OCR 检查底部输入区是否出现「逐条转发」「合并转发」，若命中则先发 `Esc` 并重检，仍未恢复则中止读取/发送。
  2. **顶部标题栏精确核验**：OCR 确认右侧顶部联系人名称精确命中白名单（自检模式仅允许精确等于 `文件传输助手`），否则立即中止。
  3. **我方绿色气泡 Y 轴截断**：自动定位右侧最下方我方绿色气泡（兼容浅色模式 `#95EC69` 与深色模式深绿气泡）底边，只提取其**下方**好友新消息，从根源避免重复读取与自回复死循环。
- **剪贴板发送通道（仅 `--self-test` 对「文件传输助手」放行）**：通过 Windows 剪贴板写入 `CF_UNICODETEXT` 文本或 `CF_DIB` 位图，`Ctrl+V` 粘贴 + `Enter` 发送，100% 兼容中文且不受输入法状态影响。

### 2. 消息防抖、记忆隔离、风格拟人化与双层熔断
- **逐人独立防抖合句**（[debounce.py](src/debounce.py)）：将好友 8~15 秒内连发的碎片短句（例如连续三条约饭消息）自动合并为单次意图再交给模型。
- **双轨隔离记忆**（[memory.py](src/memory.py)、[db.py](src/db.py)）：
  - **轨道 A（风格卡）**：每个好友独立的 `data/profiles/{contact}.yaml`，包含平均字数、标点习惯、常用口癖、3~8 组脱敏 Few-Shot 样本。
  - **轨道 B（短期对话 + 长期事实）**：按 `contact` 严格分区存储在 SQLite（[data/app.db](data/app.db)），支持近期 15 轮滑窗与关键词检索长期事实，严禁跨联系人串台。
- **双层安全熔断**（[guardrail.py](src/guardrail.py)、[notifier.py](src/notifier.py)）：
  - **L1 硬规则前置拦截**：命中 `转账`、`借钱`、`收款`、`银行卡`、`验证码`、`身份证`、`医院`、`急救`、`合同`、`报价`、索取金额句式或 `[转账]`/`[红包]` 标签时，不经模型直接转人工。
  - **L2 模型意图路由 + 容错修复**（[llm_client.py](src/llm_client.py)）：强制输出包含 `action`（`reply | reply_with_meme | handoff | ignore`）、`reason`、`replies`、`meme_tag` 的 JSON，自动剥离代码围栏并修复格式重试；涉及资金承诺、情绪冲突或未知私人事实时自动 `handoff`。
  - **静默暂停与桌面告警**：触发 `handoff` 后自动暂停该联系人自动草稿并写入 `handoff_queue`，同时通过 `winotify` 发送 Windows 右下角桌面告警。
- **免打扰与限流去重**（[config.py](src/config.py)、[guardrail.py](src/guardrail.py)）：支持凌晨免打扰时段（默认 `01:00 - 07:30` 只记不回）、自然结束语停火（`好嘞`、`收到`、`[OK]` 等）、小时回复上限、冷却时间以及 `联系人 + 内容 + 时间窗` 持久化去重。
- **表情包与视觉降级**（[vision.py](src/vision.py)）：配置 `VISION_MODEL` 时自动裁剪非文字梗图区域做简短中文语义转译；未配置时安全降级为 `[对方发了一张表情包/图片]`，并结合 [data/memes/index.yaml](data/memes/index.yaml) 匹配本地回复梗图。

---

## 二、 项目目录结构

```text
wechat-twin-agent/
├── 1_check_env.bat             # 一键环境诊断 + 生成 logs/debug_regions.png（纯英文ASCII+CRLF）
├── 2_run_simulate.bat          # 一键离线全链路端到端模拟测试
├── 3_start_copilot.bat         # 一键启动桌面副驾驶监听循环（只读/草稿模式）
├── .env                        # 本地运行环境变量（LLM/视觉模型配置、安全锁）
├── .env.example                # 环境变量模板
├── requirements.txt            # Python 依赖清单
├── pytest.ini                  # Pytest 配置
├── config/
│   ├── settings.yaml           # 全局参数（adapter、免滚动策略、防抖、限流、L1规则）
│   ├── contacts.yaml           # 好友白名单（默认全局静默，仅处理 enabled: true）
│   └── visual_layout.yaml      # 微信 4.2 相对坐标比例与红点/绿气泡/多选阈值
├── data/
│   ├── raw/sample_friend.txt   # 脱敏聊天记录示例（用于蒸馏脚本验证）
│   ├── profiles/阿哲.yaml      # 已蒸馏生成的示例好友风格卡
│   └── memes/                  # 本地表情包索引 index.yaml 与示例图片
├── logs/                       # 本地诊断日志、区域标注图 debug_regions.png 与模拟报告（已 gitignore）
├── src/
│   ├── config.py               # 配置加载与 mode="copilot" 强制安全锁
│   ├── db.py                   # SQLite 持久化（去重/消息/事实/状态/草稿/接管队列）
│   ├── debounce.py             # 每联系人独立防抖聚合适配器
│   ├── guardrail.py            # 自身过滤、L1硬拦截、结束语停火、限流与转人工
│   ├── llm_client.py           # OpenAI兼容接口调用、JSON自动修复与 MockLLM 兜底
│   ├── main.py                 # 主编排器 TwinAgent（--copilot 监听 / --simulate 模拟）
│   ├── memory.py               # 双轨记忆管理
│   ├── notifier.py             # Windows 桌面告警与日志回退
│   ├── privacy.py              # 正则脱敏（手机号/身份证/银行卡/金额）
│   ├── prompt_builder.py       # 去AI味口语约束与拟人打字节奏计算
│   ├── vision.py               # 多模态识图降级与本地梗图匹配
│   ├── visual_adapter.py       # 默认纯视觉适配器 VisualWeChatAdapter
│   ├── wechat_adapter.py       # pyweixin UIA 备选适配器与传输协议定义
│   └── tools/
│       ├── check_env.py        # 视觉/OCR 探活、debug_regions 生成与文件传输助手自检
│       └── distill_style.py    # 微信复制文本(.txt)/.jsonl 脱敏并蒸馏风格卡 YAML
├── tests/                      # 26 项核心单测与模拟测试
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

> 若从仓库根目录直接双击 `1_check_env.bat`、`2_run_simulate.bat`、`3_start_copilot.bat`，脚本已做 `chcp 65001 >nul`、`PYTHONUTF8=1` 与含空格路径引号处理，可直接使用。
> 若需启用备选 UIA 适配器（`adapter: "pyweixin"`），可按需额外克隆上游仓库：`git clone https://github.com/Hello-Mr-Crab/pywechat.git vendor/pywechat`。

---

## 四、 完整端到端使用流程

按以下 6 步即可从环境校验走到桌面微信真实副驾驶运行：

### 第 1 步：真机视觉区域校准与（可选）文件传输助手发送自检
1. 打开电脑端微信并登录，确保**主窗口在屏幕可见**（不要最小化到托盘，且完整处于显示器可视范围内避免右边缘被黑边裁切）。
2. 在微信内切到 **「文件传输助手」** 对话窗口。
3. 双击 `1_check_env.bat`，或在本机终端执行含单次自检命令：
   ```bat
   ".venv\Scripts\python.exe" -m src.tools.check_env --dump-regions --self-test
   ```
4. 查看输出与生成文件：
   - 确认运行后生成的 `logs/check_env.log` 中 `截图权限可用 (mss): True`、`本地 OCR 可用 (RapidOCR): True`、`OCR 读取顶部标题: 文件传输助手`。
   - 打开生成的 `logs/debug_regions.png`，检查**红框（左侧会话与前 5 个置顶槽位）**、**蓝框（顶部标题栏）**、**绿框（右侧聊天消息区）**、**橙框（底部输入区）**及蓝圈点击点是否贴合你的微信窗口；如有微偏可在 [config/visual_layout.yaml](config/visual_layout.yaml) 调整相对比例后重跑 `1_check_env.bat`。
   - 加上 `--self-test` 时，仅当 OCR 精确读出顶部标题等于 `文件传输助手` 才会自动粘贴发送 1 条 `[Self-Test] wechat-twin-agent visual adapter ok`。

### 第 2 步：配置大模型与可选视觉模型（`.env`）
若 `.env` 中的 `LLM_API_KEY` 为空，系统会自动启用 `MockLLMClient` 跑通全流程与测试。接入真实大模型时可从 [.env.example](.env.example) 复制生成本地 `.env` 并编辑：

```env
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=你的真实APIKey
LLM_MODEL=deepseek-chat
# 可选：填写支持图片输入的视觉模型名；留空则自动降级为 [对方发了一张表情包/图片]
VISION_MODEL=
# 安全锁：必须保持 copilot
TWIN_MODE=copilot
```

### 第 3 步：微信置顶目标好友并蒸馏个人风格卡
因为遵循置顶免滚动低风控策略（`search_pages: 0`）：
1. 在微信左侧会话栏中，将你想试用分身的 **1~5 位好友右键「置顶」**（保证出现在前 5 个置顶槽位内）。
2. 进入与该好友的聊天记录，右键多选几十条日常聊天文本 → 复制 → 粘贴保存为 `data/raw/{好友备注}.txt`（支持微信多选复制格式、`[时间] 昵称: 内容`、`昵称: 内容` 以及 `.jsonl`）。
3. 执行风格蒸馏（自动脱敏手机号、身份证、银行卡、具体金额，输出到 `data/profiles/{好友备注}.yaml`）：
   ```bat
   ".venv\Scripts\python.exe" -m src.tools.distill_style --input "data/raw/好友备注.txt" --contact "好友备注"
   ```

### 第 4 步：配置白名单（`config/contacts.yaml`）
打开 [config/contacts.yaml](config/contacts.yaml)，添加并启用目标好友（确保 `备注名` 与微信顶部标题栏及风格卡里的 `contact` 完全一致；未启用的联系人与所有群聊/公众号默认完全静默）：

```yaml
contacts:
  好友备注:
    enabled: true
    pinned: true
    relationship: "好友关系说明"
    profile: "好友备注.yaml"
    debounce_seconds: 10.0
    allow_meme: true
    notes: "补充习惯说明"
```

### 第 5 步：运行离线端到端全链路模拟验收
双击 `2_run_simulate.bat`（等价于 `".venv\Scripts\python.exe" -m src.main --simulate`），查看输出及生成的 `logs/simulation_report.log`。该模拟会完整验证：
1. 10 秒内连发 3 条约饭短句 → 防抖合句 → 拟人拆句与打字节奏；
2. 收到动画表情/梗图 → 视觉安全降级 → 自然接梗与本地梗图匹配；
3. 收到 `好嘞` 等自然结束语 → 自动停火（`ignore`）；
4. 收到 `急用钱转我500` → L1 前置硬熔断 → 暂停联系人并入人工接管队列；
5. 非白名单联系人完全静默拦截，且真实外发数为 `0`。

### 第 6 步：启动副驾驶实时监听
保持微信窗口桌面可见，双击 `3_start_copilot.bat`（或执行 `".venv\Scripts\python.exe" -m src.main --copilot`）。
- 收到置顶白名单好友消息后，经防抖与熔断路由，控制台会实时打印 `[COPILOT 草稿]`（拟回复短句、匹配表情包路径、建议节奏与理由）并持久化存入 `data/app.db` 的 `copilot_drafts` 表；触发敏感规则则暂停该好友并弹出 Windows 桌面告警通知。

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
| 启动副驾驶监听（可选轮数上限） | `".venv\Scripts\python.exe" -m src.main --copilot`（调试可用 `--max-cycles 5`） |

---

## 六、 验证现状说明

- **单元与集成测试**：`".venv\Scripts\python.exe" -m pytest` 全部 **26/26 通过**（覆盖防抖合句、正则脱敏与风格蒸馏、L1/L2 熔断与 `copilot` 安全锁、双轨记忆隔离、离线 4 场景模拟、红点过滤、绿气泡截断、多选遮挡恢复、槽位白名单 OCR 与 `debug_regions` 生成）。
- **本机微信 `4.2.0.13` 实测诊断**：已于 `2026-11-28` 在本机交互桌面完成 `1_check_env.bat` 实机探测，成功定位窗口 `HWND=199542`（`896x647` 深色模式）、生成 `logs/debug_regions.png` 并精确 OCR 读出 `文件传输助手`；`--self-test` 对「文件传输助手」的实际剪贴板发送尚未在本地显式触发（日志状态为 `skipped`），可按第四部分第 1 步执行单次验证。
