# 前端高颜值科技风重构提示词（WeChat Twin Copilot UI Spec）

> **宿主架构已解耦**：Python 后端 `src/web_panel.py` 现已改为直接托管静态目录 `src/web_ui/`。每次请求 `http://127.0.0.1:8765/` 都会实时读取 **`src/web_ui/index.html`**（也支持同目录下 `/assets/*.css`、`/assets/*.js`、`/assets/*.svg`），修改 HTML 后直接在浏览器按 **F5 刷新即可热生效，无需重启 Python 服务**。

---

## 一、 可直接复制给其他 AI 的完整提示词（Master Prompt）

```markdown
你是一位专精任务控制中心（Mission Control）、精密仪器 HUD 与高质感暗黑 Bento 界面的高级前端设计师兼工程师。

请为本地桌面 AI 微信数字分身副驾驶系统 **WeChat Twin Copilot** 彻底重写 `src/web_ui/index.html`（单文件 HTML5 + CSS3 + 原生 Vanilla JS），使其具备极强的**未来科技感、精密机械/航空航天遥测美感与温润的交互手感**，同时 100% 对接现有的本地后端 REST API。

### 1. 硬性工程与安全红线（必须严格遵守，否则自动化测试会报错）
1. **零外链离线运行**：严禁引入任何外部 CDN（禁止 `https://cdn.`、`https://unpkg.com`、`https://fonts.googleapis.com`、Tailwind CDN、Vue/React CDN 等），全部样式、SVG 图标与脚本必须内联写在单文件 `src/web_ui/index.html` 中（如拆分文件只能放 `/assets/...` 本地路径）。
2. **页面标题标识**：HTML 内必须保留 `WeChat Twin Copilot` 字样（自动化冒烟测试会校验）。
3. **防 DOM XSS 与中文编码规范**：
   - 所有来自后端的文本字段（`contact`、`incoming_text`、`reason`、`snippet`、`user_instruction`）必须经过 `escapeHtml` 转义后再渲染。
   - **禁止**在 `onclick="..."` 中使用 `encodeURIComponent(...)` 拼接单引号参数！一律用 `data-contact="..."` / `data-draft-id="..."` 属性配合事件委托或 `addEventListener`。
4. **编辑防覆盖锁**：当用户光标正在编辑某个草稿的 `<textarea>` 或重生成指引 `<input>` 时，每 2.5 秒的自动轮询必须暂停覆盖当前草稿，并且保留未发送的本地草稿文本缓存（`draftEdits`、`instrEdits`）直到用户点击批准/重生成/丢弃。

### 2. 视觉与科技感设计方向（拒绝廉价“纯蓝黑赛博霓虹”）
- **视觉基调（Obsidian Telemetry + Tactile Bento）**：
  - 主背景：深邃曜石黑 `#070B12` 叠加极细 1px 点阵网格纹理（radial-gradient `1px`）+ 顶部微弱环境光晕（径向渐变 `#0D2824` / `#0C1E35`）。
  - 卡片材质：半透明磨砂暗金属面板 `rgba(14, 21, 34, 0.82)` + `1px solid rgba(148, 163, 184, 0.14)` 细边框 + 顶部 1px 内高光边缘（`inset 0 1px 0 rgba(255,255,255,0.06)`），配合精密卡片角标/微刻度线 SVG。
  - 配色克制高对比：
    - 遥测主色（正常/在线）：翡翠光谱绿 `#10B981`
    - 主动自动回话高亮：琥珀警戒金 `#F59E0B`
    - 熔断/急停/遮挡告警：珊瑚雷达红 `#EF4444`
    - 数据遥测辅助色：冰青激光蓝 `#38BDF8`
  - **字体与数字排版**：标题用系统无衬线紧字距，所有 HWND、像素尺寸 `WxH`、倒计时秒数、限流计数 `x/12`、时间戳强制使用 `font-variant-numeric: tabular-nums` + 等宽字体 `ui-monospace, SFMono-Regular, Consolas, monospace`。
- **交互动效与细节质感**：
  - 顶部 **Command Dock（航天指挥条）**：
    - 左侧：带动态呼吸灯脉冲点（Live Pulse SVG/CSS）的系统徽标 `WeChat Twin Copilot` + `mode=copilot` 遥测胶囊 + 当前状态总指示灯。
    - 右侧三个核心实体感开关：
      1. **「自动回话(免审批)」分段开关**（开启时按钮发光并提示无需审草稿直发）
      2. **「键鼠8s保护」开关**（关闭时显示实时响应灯）
      3. **「全局急停」安全拉闸按钮**（红色警戒斜纹边框风格）
      4. 手动刷新按钮
  - **顶部 Telemetry Bento（4 卡遥测条）**：
    - 微信窗口句柄 `HWND` & 尺寸 `WxH`
    - 窗口可见与遮挡探测（实时绿灯/红灯告警条）
    - 键鼠空闲保护读数（含进度条或状态芯片：已关闭时显示“实时无等待”）
    - 最近扫描时间（带最近扫描延迟微动画）
  - **主操作台两栏布局**：
    - **左主栏（审批与对话流）**：待审核草稿流（支持切换“仅待审核 / 全部记录”），每张卡片顶部展示联系人 + ID + 时间 + 状态胶囊；来信气泡和可编辑多行回复输入框上下/左右对照；每行一条微信气泡的视觉化行号提示；若含 `meme_tag` 则展示带角框的梗图预览（`/api/meme?tag=...`）；底部操作条集成「批准并发送」「指引输入 + 重新生成」「丢弃」。
    - **右副栏（安全雷达 + 联系人白名单矩阵）**：
      - 人工接管熔断队列（红框高亮触发层 `L1`/`L2` 与原因，支持一键「解除暂停并标记已处理」）。
      - 白名单好友矩阵：显示关系标签、每小时配额 **SVG 进度条**（`replies_last_hour / max_replies_per_hour`）、双锁/暂停状态胶囊，以及每个启用好友独立的「开启/关闭免审批自动回」开关与「解除暂停」按钮。
  - **悬浮 Toast 提示栈**：右下角科技感毛玻璃通知条（成功/警告/错误带 3.2s 进度退条）。

### 3. 完整后端 REST API 契约（严禁改名或漏字段）

#### GET 接口
1. `GET /api/state`（推荐主轮询接口，每 2.5s 拉取一次）
   返回：
   ```json
   {
     "health": {
       "hwnd": 123456,
       "window_rect": { "left": 0, "top": 0, "right": 865, "bottom": 588, "width": 865, "height": 588 },
       "window_ok": true,
       "window_status_reason": "",
       "user_idle_seconds": 3.2,
       "idle_guard_enabled": false,
       "idle_guard_seconds": 0.0,
       "configured_idle_guard_seconds": 8.0,
       "user_is_idle": true,
       "last_scan_time": 1797084000.0,
       "last_defer_reason": "",
       "mode": "copilot",
       "allow_auto_send_env": false,
       "auto_reply_enabled": false,
       "emergency_stop": false,
       "contacts": { "...": "同顶层 contacts" }
     },
     "drafts": [
       {
         "id": 7,
         "contact": "示例好友",
         "incoming_text": "晚上吃啥",
         "action": "reply",
         "replies": ["行啊 7点半见"],
         "edited_replies": [],
         "meme_tag": "笑死",
         "reason": "决策原因",
         "user_instruction": "",
         "status": "draft | approved | auto_sent | regenerated | discarded",
         "created_at": 1797084000.0
       }
     ],
     "handoffs": [
       {
         "id": 1,
         "contact": "示例好友",
         "layer": "L1 | L2",
         "reason": "L1命中敏感词: 急用钱",
         "snippet": "急用钱转我500",
         "status": "pending | resolved",
         "created_at": 1797084000.0
       }
     ],
     "contacts": {
       "示例好友": {
         "name": "示例好友",
         "enabled": true,
         "pinned": true,
         "auto_send": false,
         "can_auto_send": false,
         "voice_policy": "ask_followup",
         "relationship": "死党",
         "status": "active | paused",
         "reason": "",
         "replies_last_hour": 2,
         "max_replies_per_hour": 12,
         "last_reply_at": 1797084000.0
       }
     },
     "emergency_stop": false
   }
   ```
2. `GET /api/meme?tag=<urlEncodedTag>` -> 直接返回 PNG/JPG 表情包图片（`<img>` 加载失败时安全隐藏）。

#### POST 接口（请求与响应均为 `application/json`）
1. `POST /api/drafts/{id}/approve`
   - Body: `{ "replies": ["第一行气泡", "第二行气泡"] }`
   - 响应: `{ "ok": true, "interrupted": false, "draft": { ... } }`（HTTP 409 代表草稿已被处理或当前发送延后）
2. `POST /api/drafts/{id}/regenerate`
   - Body: `{ "instruction": "更简短随意" }`
   - 响应: `{ "ok": true, "draft": { ... } }`
3. `POST /api/drafts/{id}/discard`
   - Body: `{}`
4. `POST /api/handoffs/{id}/resolve`
   - Body: `{ "unpause": true }`
5. `POST /api/contacts/{encodeURIComponent(name)}/unpause`
   - Body: `{}`
6. `POST /api/contacts/{encodeURIComponent(name)}/auto-send`
   - Body: `{ "auto_send": true | false }`
   - 响应: `{ "ok": true, "contact": "...", "auto_send": true, "can_auto_send": true }`
7. `POST /api/auto-reply`
   - Body: `{ "enabled": true | false }`
   - 响应: `{ "ok": true, "auto_reply_enabled": true, "contacts": { ... } }`
8. `POST /api/idle-guard`
   - Body: `{ "enabled": true | false }`
   - 响应: `{ "ok": true, "idle_guard_enabled": false, "idle_guard_seconds": 0.0 }`
9. `POST /api/emergency-stop`
   - Body: `{ "stopped": true | false }`
   - 响应: `{ "ok": true, "emergency_stop": true }`

请直接输出完整、可运行、无任何省略注释的 `src/web_ui/index.html` 文件内容。
```
