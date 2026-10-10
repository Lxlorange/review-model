# reviewagent-dev 代码导读

这份导读按源码当前写法说明这个服务做什么、一次审查从哪进、中间经过谁、结果落到哪。仓库里的 `refs/reviewagent-dev/docs/ARCHITECTURE.md` 和 `README.md` 有一部分行数、默认轮次和 Skill 数量已经落后于代码，读流程时以本文和源码为准。

## 1. 这个程序在做什么

它是一个按 GB/T 1.1-2020 审查标准化文件的服务。输入是一份草案（文本、docx、doc 或 pdf），输出是一份 Markdown 审查报告，以及结构化的问题列表。

分工是固定的：

- 主模型负责编排。它看到系统提示词和工具列表后，自己决定下一步调哪个工具。
- 14 个 Skill 是审查手册。真正出问题的是 14 个专职子模型，每个子模型只看一个 Skill 和整篇正文。
- 代码负责解析文档、并行调用、去重、复核、看图验证、在 Word 里定位，以及把报告写回磁盘。

生产上实际执行的是 Skill 01 到 14。`15_formatting_layout`（编排格式）仍在目录里，覆盖度检查已经把它排除在外。

## 2. 建议的阅读顺序

先顺着一次外部审查把主链路走完，再回头看工具实现。

| 顺序 | 文件 | 看什么 |
| --- | --- | --- |
| 1 | `src/api/main.py` 里的 `external_review_submit`、`run_external_review_sync` | 请求怎么进来，审查怎么跑完 |
| 2 | `src/core/agent.py` 的 `SYSTEM_PROMPT` 和 `agent_loop` | 主模型每一步在干什么 |
| 3 | `src/core/tools.py` 的 `run_subagents_parallel`、`call_agent` | 14 个 Skill 怎么并行执行 |
| 4 | `skills/INDEX.md` 和任意一个 `skills/0x_*.md` | 一条规则长什么样 |
| 5 | `src/api/main.py` 的 `_extract_findings`、`_review_findings` | 模型停下之后代码还做什么 |
| 6 | `src/core/ai_client.py` | 请求怎么发到模型服务 |

其余文件按需要再读：`reviewer.py` 是逐条复核，`locator.py` 是字符级定位，`doc_verifier.py` 是版面提取和看图，`docx_parser.py` 是 Word 抽文本，`skill_store.py` 是 Skill 加载，`database.py` 是任务状态。

## 3. 三条入口，只有一条是产线

### 3.1 外部产线（要看的主路径）

`POST /api/v1/external/review/submit` 收 JSON 文本，`POST /api/v1/external/review/upload` 收文件。两者都要请求头 `X-API-Key`，对应环境变量 `EXTERNAL_API_KEYS`。接口立刻返回 `job_id`，审查在线程池里跑。

之后用这三个接口取结果：

- `GET /api/v1/external/review/status/{job_id}`
- `GET /api/v1/external/review/report/{job_id}`
- `GET /api/v1/external/review/trajectory/{job_id}`

默认审查轮数是 2，由 `DEFAULT_NUM_RUNS` 控制，接口参数允许 1 到 3。配置里上限写到 5，提交接口把超过 3 的值改回默认。

### 3.2 命令行

`python src/agent.py` 进入 `core/agent.py` 的 `main()`。每次输入单独开一段对话，系统提示词加上用户原话，然后进入 `agent_loop`。这条路径不会替模型创建 session，模型要自己调 `session_create`。

### 3.3 内部上传接口

`POST /api/review` 不走 `agent_loop`。它解析文件后，直接调用 `run_subagents_parallel`，分组方式写死在 `get_default_skills()` 里，其中包含 Skill 15。报告由代码拼出来。这条路径适合看“子模型怎么出 findings”，不能当成产线流程。

另外还有 `src/api/openai_compat.py`，给动态评测用的 OpenAI 兼容接口。它会换上同一份 `SYSTEM_PROMPT`，可以按请求禁用部分工具。它不影响 `/api/v1/external/review/*`。

## 4. 一次外部审查的全过程

下面按 `run_external_review_sync` 的实际顺序写。

```text
submit / upload
    │
    ├─ 生成 job_id，任务记为 pending，丢进线程池
    │
    ▼
run_external_review_sync
    │
    ├─ 正文写成 data/uploads/{job_id}.txt
    ├─ 若带了原始文件，用 PyMuPDF 抽一版版面摘要
    ├─ 拼出两条消息：SYSTEM_PROMPT + 用户指令
    │
    ├─ 默认两轮 agent_loop 并行
    │     每轮自己选一个 API key，seed 固定为 42
    │
    ├─ 从每轮消息里抽出 findings
    ├─ 按（章节, 问题）合并，记下检出了几轮
    │
    ├─ 代码层复核（见第 7 节）
    ├─ 用复核后的 findings 重写报告里的「详细问题清单」
    └─ 任务记为 completed
```

用户消息里有一句关键说明：session 和 task 已经由服务创建，模型应跳过 `session_create`、`task_create`，直接审查。所以产线上系统提示词里的 “Phase 0 必须先 session_create” 会被这条用户消息盖掉。命令行没有这句话，模型仍会走 Phase 0。

有原始文件时，用户消息末尾会附上 PyMuPDF 抽出的版面摘要（标题、封面、表、图、终结线）。纯文本提交没有这份摘要，模型只能看 txt。

若配置了 `FORWARD_TARGET_URL`，同一份任务会再转发给别的端口。转发失败不影响本机这次审查。

## 5. 主模型循环

`agent_loop`（`src/core/agent.py`）本身不含审查规则。它反复做四件事：

1. 把当前全部消息和全部工具定义发给模型。温度是 0。
2. 模型若还在调工具，就执行工具，把结果作为 `role=tool` 追加回去。
3. 模型若不再调工具，把最后一条回复放进消息，循环结束。
4. 连续两次接口失败才中断。单次失败会把错误写回消息，让模型自己决定要不要重试。

工具参数不是合法 JSON 时，循环不会崩溃。若失败的是 `run_subagents_parallel`，返回文本会要求模型缩短任务描述后重试，不要改成串行 `call_agent`。

调用期间有后台心跳，默认每 15 秒写一次。任务超过 30 分钟没有心跳，启动清理会把它当成僵死任务。

思考模式默认关闭。只有环境变量 `MODEL_ENABLE_THINKING` 为 true 时，`ai_client.py` 才会在请求里加上 `thinking`。`MODEL_MAX_TOKENS`、`MODEL_REASONING_EFFORT` 同样只在配置了之后才发送。

## 6. 14 个 Skill 是怎么执行的

系统提示词把主模型钉在一条硬约束上：第一轮审查必须一次调用 `run_subagents_parallel`，里面放 14 个子任务，每个子任务一个 Skill。没有对应内容时返回空数组，不能编造问题。`problem` 和 `suggestion` 里不能写 “第 x.x 条”，依据写在 `rule_ref`。

`run_subagents_parallel`（`src/core/tools.py`）做的事：

1. 优先按 `doc_path` 读正文。txt 直接读，docx/doc 走解析器，pdf 走 pdfplumber。这样主模型不用把整篇正文塞进工具参数。
2. 为每个子任务起一个线程，调用 `call_agent`。
3. 默认 `ensemble=True`，每个 Skill 再用两个 seed 各跑一次，结果合并。这是 Skill 内部的两次，和产线外层的 `num_runs` 是两层。
4. 解析每个子模型返回的 JSON 数组，按章节、原文、问题、所用 Skill 去重。
5. 完整结果写入临时 json，返回给主模型的只有一份短摘要：审查了哪些 Skill、各有几条、文件路径、零发现警告。主模型要用 `read_file` 才能看到全文。

`call_agent` 才是真正的审查调用。它不走工具循环，一次请求就要求返回 JSON。消息是这样叠的：

1. 一段固定系统说明：字段必须有 `chapter`、`original_text`、`problem`、`suggestion`、`skill_used`、`rule_ref`；先对照 Skill 里的 “可审查的内容” 和 “不应审查的内容”；不要写 GB/T 条款号。
2. 一条用户消息，内容是该 Skill 的整篇 Markdown。
3. 一条用户消息，内容是待审正文。
4. 一条用户消息，内容是主模型写的短任务。任务短于 80 字时，代码会把 Skill 里的检查模板补进去。

所以子模型看到的是 “一份 Skill + 整篇正文”，不是 14 份 Skill 堆在同一次请求里。GB/T 1.1 的条文没有整本送进上下文，规则已经写进各 Skill。

主模型拿到摘要之后，提示词还要求它继续：

- `assess_coverage`：看 01–14 哪些 Skill 没跑到、哪些检查项没有对应 finding。Skill 15 不在这张表里。
- `supplement_review`：对漏掉的检查项再派一个子模型。
- `review_finding`：主模型侧的逐条复核。
- `cross_validate`：查跨 Skill 矛盾，例如第 2 章写了 “无引用文件”，正文却出现 “应符合”。
- `extract_findings_from_report` 和 `report_save`：先出报告，再把结构化 findings 存下来。

这些步骤由模型决定是否调用。代码不会在 `agent_loop` 里替它补上。

## 7. 模型停下之后，代码还做一轮

`agent_loop` 返回后，产线不直接采用模型最后一句话。`_extract_findings` 按下面顺序找结构化结果：

1. `report_save` 参数里的 `findings`
2. `report_save` 的 `findings_path` 文件
3. `extract_findings_from_report` 的返回
4. 报告正文的文本解析
5. `session_update` 里的 findings
6. `write_file` 或最后一条助手回复

然后 `_review_findings` 再过一遍。这一段不由主模型编排：

| 步骤 | 做什么 |
| --- | --- |
| 语义去重 | 再调一次模型，把说法不同、其实是同一问题的条目合成一条，检出次数相加，上限 5 |
| 版面核对 | 有原始文件时，用 PyMuPDF 标题核对 “缺条号、缺标题” 一类说法 |
| 逐条复核 | 检出次数达到 5 的直接标 high；其余并行调用 `reviewer.py`，给出置信度、证据、要不要看图 |
| 强制看图 | 描述里出现空白单元格、一字线、上下标、合并单元格、缩进、空行、悬置段，或章节含 “封面”，一律看图 |
| 看图 | 只对需要看图、且有原始文件的条目，把对应页渲染后交给视觉模型 |
| 综合 | 已有看图结果且检出次数达到 4 的维持 high；其余再让复核模型结合看图结论改置信度 |
| 定位 | 有 docx/doc 时，为每条问题找原文片段和字符偏移，供文档端跳转 |

报告文件优先用模型通过 `report_save` 写下的那份。代码会改掉模型编造的日期和会话号，并按原文在正文中的位置重写 “详细问题清单”。清单每条包含章节、原文、问题、建议、置信度、复核说明、多轮检出次数，需要看图时还有视觉结论。

## 8. 结果放在哪里

外部任务的数据目录由 `DATA_DIR` 决定，默认是 `/var/data/reviewagent`。本地没配这个变量时也是这个路径，不是仓库下的 `data/`。

| 路径 | 内容 |
| --- | --- |
| `{DATA_DIR}/uploads/{job_id}.txt` | 送审正文 |
| `{DATA_DIR}/uploads/` 下的原始文件 | upload 接口保存的 docx/pdf |
| `{DATA_DIR}/reports/{文件名}_{job_id}.md` | 最终报告 |
| `{DATA_DIR}/tasks/{job_id}_messages.json` | 最后一轮的完整消息，便于回放 |
| `{DATA_DIR}/tasks/{job_id}_run{i}_trajectory.json` | 每一轮的工具轨迹 |
| `{DATA_DIR}/tasks/{job_id}_trajectory.json` | 各轮合并后的轨迹 |
| `{DATA_DIR}/tasks/{job_id}_traces.json` | OpenTelemetry 跨度 |
| SQLite | 任务状态、进度、问题列表、token 用量 |

命令行和内部 `/api/review` 用的是仓库里的 `sessions/`、`tasks/`、`reports/`、`input/`，与外部目录分开。

## 9. 读代码时容易看错的地方

- 系统提示词和提交时的用户消息都写着 “15 个 Skill”。`assess_coverage` 的正则只认 `01` 到 `14`，注释写明 Skill 15 已停用。产线主路径应理解为 14 个审查 Skill。
- 系统提示词要求先 `session_create`。外部用户消息要求跳过。两条都在同一次请求里，以用户消息为准。
- `run_subagents_parallel` 的工具说明写着 “便利工具，不是必须”。系统提示词后半段把它改成了第一轮的硬约束。以系统提示词为准。
- 外层 `num_runs`（默认 2）和 Skill 内的 `ensemble`（每个子模型再跑 2 次）会叠在一起。看轨迹里的调用次数时要把这两层分开。
- 子模型使用 `response_format: json_object`，系统说明却要求返回 JSON 数组。不同模型对这个组合的遵守程度不一样，解析失败时该 Skill 的发现会被丢掉，并在日志里留下 parse failed。
- `get_default_skills()` 把多个 Skill 捆在一个子任务里，还包含 Skill 15。它只服务于内部 `/api/review`，产线主模型被要求一 Skill 一子任务。
- 文档变长时，系统提示词要求先 `document_get_info`，超过约 20 页就分块。外部接口已经把正文落成 txt，模型是否分块仍由它自己决定。
