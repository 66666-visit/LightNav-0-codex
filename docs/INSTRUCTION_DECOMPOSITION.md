# SGLD：Span-Grounded Landmark Decomposition

> 状态：**未 commit / 未 push**。分支 `experiment/instruction-decomposition`，
> 基线 HEAD `37a67bb`（tag `baseline-memory-admission-c-88-sr76.14`）。
> 本文件记录离线解析/编译阶段；该阶段只新增独立模块，**没有修改 C 组任何文件**。
> 运行时接入（默认关闭的 `--instruction_decomposition_enabled`）见
> [SGLD_RUNTIME_INTEGRATION.md](SGLD_RUNTIME_INTEGRATION.md)；运行时接入未启动
> GPU、Habitat、YOLO、OCR、Qwen 视觉模型或任何外部 API。

---

## 1. 模块定位

C 组解决的是 **Memory Selection / Admission**：哪些历史事实值得进入
LightNav 原有 Prompt。SGLD 解决的是它上游的 **Instruction Parsing /
Landmark Decomposition**：原始导航指令里到底有哪些地标、属性、空间关系、
否定条件和顺序，哪些内容根本不该变成感知查询。

两者是上下游关系：

```text
原始指令
  └─ SGLD（本轮，离线）
       ├─ Instruction Decomposer  → 结构化、可追溯的地标计划
       └─ Query Compiler          → 未来感知实验可消费的查询 / cue / 约束
  └─ LightNav 运行时（未接入） → C 组 Memory Admission → 原 Prompt → 动作
```

SGLD 不进入 LightNav Prompt，不参与动作解码，不改变 STOP，不读写
MemoryManager / ObjectNode / Evidence，也不重新实现 C 组的任何算法。

---

## 2. 开发前只读检查结果

| 检查项 | 证据 | 结论 |
| --- | --- | --- |
| 仓库实际路径 | `pwd` / `git rev-parse --show-toplevel` | `/home/lilixing/projects/LightNav-0-sgld`，是 `LightNav-0-codex/.git` 的 linked worktree |
| 当前 branch | `git branch --show-current` | `experiment/instruction-decomposition` |
| 当前 HEAD | `git log -1` | `37a67bb8bcf1b472f712b01cc6b30a31320e38bf`，2026-11-28 |
| 工作区状态 | `git status --porcelain` | 开发前 clean；开发后仅 4 个新增未跟踪路径 |
| C 组基线 commit | `git tag -n99 -l baseline-memory-admission-c-88-sr76.14` | 轻量 tag 直接指向 `37a67bb`，即 88 Episode SR=76.14% 的声明基线 |
| C 组真实配置 | `scripts/run_memory_admission_c_168.sh` + `docs/CONFIGURATION.md` §C arm | C = H1 + `--spatial_l3_history_admission_mode once_per_object`；冻结的 client flags 完整保留在同一脚本 |
| `once_per_object` 实现 | `src/lightnav/memory/history_admission.py`（`HistoryAdmissionGate`）、`src/lightnav/memory/spatial_l3_config.py`、`src/lightnav/memory/manager.py` | 对象级、Episode 局部、Prompt token audit 后提交的 admission gate |
| 88 Episode 原始结果目录 | 本机全盘未找到 `output/memory_admission_c_88_fixed_20261129_231224` | **缺失**。本机没有 `output/`；结果只以 tag 名称（SR 76.14）留下声明 |
| 88 Episode 对应的启动脚本 | `grep -rn memory_admission scripts/` | **缺失**。仓库里只有单 Episode 的 `run_memory_admission_c_168.sh`，没有 88 Episode 的 C 启动器 |
| 当前代码是否含最新 C 改动 | `git status`；HEAD 即 tag；`85fa1b6`/`3d60932` 是 OVF 实验分支提交，不在本 HEAD | 是。本 worktree 的 C 组代码就是被标记的 76.14 基线；OVF 分支的接入改动没有进入本 worktree |

### 2.1 必须明确报告的证据缺口

1. **88 Episode 原始 artifacts 不在本机**：没有 `summary.json`、逐 Episode
   trace 或指标文件可以直接复核 76.14 / 70.25 / 64.09 / 3.544。能确认的是
   commit 和 tag 声明；不能从本机重新计算这些指标。
2. **88 Episode 的 C 启动器未入库**：`run_memory_admission_c_168.sh` 是单
   Episode（Habitat episode 168）脚本，但其冻结的 CLIENT_ARGS 正是文档定义的
   C arm。88 Episode 运行时的 manifest 路径来自
   `scripts/run_geometry_on_demand_88.sh` 的同类约定，但该 C 88 启动器本身
   没有版本化。
3. **命名歧义**：`docs/CONFIGURATION.md` 中 “C arm” 指
   H1 + `once_per_object`，且 168 脚本使用
   `--spatial_l3_grounder_selection eligible`；同一文档在 instance-grounding
   消融里又把 d659e57 的 `argmax` 全指令路径称为 “ablation C”。用户描述中的
   “argmax” 混淆了这两个 C。本轮没有修改任何一侧，按 tag + 168 脚本作为 C arm 配置的唯一
   可版本化证据；不声称它逐字等同于未入库的 88 Episode 启动器。
4. **Qwen3.5-4B 加载方式未找到可靠实现**：仓库中只有 README 的模型对比表，
   没有 Qwen3.5-4B 的加载类、权重路径或已验证调用。按任务要求，本轮只实现
   可插拔 Backend 接口，不猜测 `AutoModel` / `from_pretrained`，不下载模型。
5. **OVF / ICVP 不在本 HEAD**：OVF 位于 `experiment/l3-instance-disambiguation`
   （`85fa1b6`、`3d60932`），ICVP 位于 `experiment/c-icvp`（`448990d`）。本轮
   worktree 中没有这两个实现，因此不会被本模块修改或调用。

### 2.2 C 组保护检查

开发前后 `git diff HEAD -- <受保护文件>` 均为空。受保护文件包括：

```text
src/lightnav/memory/manager.py
src/lightnav/memory/history_admission.py
src/lightnav/memory/spatial_l3_config.py
src/lightnav/memory/instruction_landmarks.py
src/lightnav/habitat/policy.py
src/lightnav/habitat/prompt_artifacts.py
src/lightnav/habitat/runner.py
src/lightnav/prompts.py
```

`scripts/parse_instruction_diagnostics.py` 每次运行都会用
`git diff --stat -- <受保护文件>` 复核并打印 `C-arm protected files untouched`。

---

## 3. 算法结构

### 3.1 两段式：提议（backend）+ 确定性落地（grounding/binding）

```text
LandmarkDecomposer.decompose(instruction)
  1. backend.propose(instruction)          # 只提议 mention 文本，可选
       ├─ RuleBasedProposer（默认，CPU，确定性）
       └─ CallableBackend（可接本地已验证 loader，当前未接 Qwen）
  2. _ground_proposals(instruction)        # 确定性地定位原文 span
  3. _bind(instruction, mentions)          # 确定性地生成关系/约束/顺序/STOP
  4. validate_parse(parse)                 # JSON schema + span 再校验
```

关键约束：**backend 不能凭空创造地标**。它给出的每个短语必须能在原始指令
中逐字定位；定位失败会写入 `rejected_candidates`（`stage="backend"`，
`source_span=None`，`reason="backend_span_not_found"`），绝不会被改成另一个
物体。backend 也不能决定关系或顺序，这些一律由第 3 步按原文重新推导。

### 3.2 确定性 Query Compiler

```text
QueryCompiler.compile(parse)
  - object_query   仅限 confirmed、positive、object 类型且非 attribute
  - region_cue     房间/区域，保留但不作为普通物体查询
  - path_cue       path / 路径，单独 cue
  - ocr_text       独立字段，不进入任何 query 列表
  - negative_constraint  否定地标只保留为约束
  - rejected_candidates  每个被拒绝的候选都带 reason code
  - unresolved      uncertain 地标不强行生成目标
```

编译器不产生同义词、不做词形替换、不扩展原文中不存在的物体。`query_text`
只能是 landmark 的原始 head span，或者有 `Normalization` 记录解释的拼写修正。

---

## 4. Schema

### 4.1 顶层字段

| 字段 | 说明 |
| --- | --- |
| `schema_version` | `sgld-1.0` |
| `raw_instruction` | 原始指令，逐字符保留；任何序列化都不得改写 |
| `backend` | `rule_based_v1` / `rule_based_fallback` / backend 名称 |
| `segments` | 句子级 span 与 text，含 `has_stop` / `has_constraint` |
| `ordered_landmarks` | 按 source span 升序的地标列表 |
| `constraints` | `negative_condition` / `conditional_correction` |
| `relations` | 空间/结构关系，每个都有 source span 与至少一个 ID/实体端点 |
| `stop_condition` | STOP 目标、关系、动作（wait） |
| `ocr_texts` | 独立 OCR 文本 |
| `actions` | 逐字动作短语（turn right / continue / stop ...），不进入查询 |
| `rejected_candidates` | 所有被拒绝候选与 reason |
| `normalizations` | 顶层拼写/词边界修正记录（允许跨 landmark） |
| `warnings` | 推断、ASR、去重、fallback 等显式警告 |

### 4.2 Landmark 字段

| 字段 | 说明 |
| --- | --- |
| `landmark_id` | `lm_N` |
| `source_span` / `source_text` | 原文精确切片 |
| `normalized_phrase` | 默认为原文；仅拼写/词边界修正时不同 |
| `head_noun` / `head_span` | 中心名词 + 其原文 span |
| `landmark_type` | `object` / `region` / `path` / `surface` / `attribute_entity` / `unknown` |
| `role` | `target` / `source` / `passage` / `reference` / `verification` / `stop_target` / `constraint` / `attribute` |
| `attributes` | 每个属性有独立 `source_span` 与 kind（color / appearance / material / sequence / collective / qualifier / quantity） |
| `polarity` | `positive` / `negative` |
| `sequence_index` | 1-based，按原文出现顺序，经 schema 校验连续性 |
| `relations` | 关系 ID 反向引用 |
| `mentions` | 同一实体的后续重复提及（如第二次 “doors”） |
| `normalizations` | 该地标的修正记录 |
| `confidence` / `status` | `confirmed` / `uncertain` / `rejected` |

### 4.3 硬不变量

1. 任何 `*_text` 必须等于 `raw_instruction[source_span]`，`validate_parse` /
   `validate_compiled` 会逐条重新切片校验。
2. `head_span` 必须在 landmark span 内；若 `head_noun` 与原文不同，必须存在
   同一 span 的 `Normalization` 解释它。
3. `sequence_index` 必须从 1 连续，`ordered_landmarks` 必须按 span 升序。
4. 关系必须至少有一个 `subject_id` / `object_id` / 实体端点，ID 必须存在。
5. 约束、STOP、OCR、segments、rejected、normalizations 的 span 全部精确。
6. `normalized_phrase != source_text` 时必须带 reason 的 normalization。
7. JSON round-trip 后 `to_dict()` 必须逐字段相等。

### 4.4 Rejection reason code

`asr_motion_word`、`glued_connectives_split`、`surface_relation_anchor`、
`generic_noun`、`direction_correction_phrase`、`negative_polarity`、
`attribute_of_host`、`uncertain_status`、`unknown_type`、
`not_source_grounded`、`closed_class_word`、`action_word`、`connective`、
`temporal_word`、`spatial_relation_word`、`pronoun`、`overlapping_mention`、
`backend_span_not_found`、`backend_rejected`、`ocr_text_separate`。

`rejected_candidates` 同时保留 decomposer 阶段和 compiler 阶段的拒绝，所有条目
必须有非空 reason。

---

## 5. 四条 Episode 的完整解析结果

完整 JSON 由以下命令生成（`output/` 被 `.gitignore` 忽略，不进入本次提交）：

```bash
PYTHONPATH=src python scripts/parse_instruction_diagnostics.py --all \
    --out-dir output/sgld_diagnostics_final
```

产物：`output/sgld_diagnostics_final/<episode>.parse.json`、
`<episode>.queries.json`、`<episode>.report.json`、`summary.json`、
`summary.md`。以下为语义层的完整摘要。

### 5.1 Episode 625

原文：

> Wall through the room to the next set of doors. You will see a gray plaque
> saying "SALA XVI" on the floor to your left. If you don't, you went the wrong
> way. Turn around and go the correct way.

| ID | 原文 | 类型 | 角色 | 极性 | 属性 | 重复提及 |
| --- | --- | --- | --- | --- | --- | --- |
| lm_1 | `room` | region | passage | + | — | — |
| lm_2 | `next set of doors` | object | target | + | sequence=`next`; collective=`set of` | — |
| lm_3 | `gray plaque` | object | verification | + | color=`gray` | — |

关系：

- `passage` / `through` / `through the room` → lm_1
- `destination` / `to` / `to the next set of doors` → lm_2（subject lm_1）
- `locative` / `on` / `on the floor` → lm_3，anchor=`floor`（surface，不是对象查询）
- `direction` / `to` / `to your left` → lm_3，value=`left`

约束：`conditional_correction`，subject=lm_3（plaque），condition=`If you don't,`，
actions=`Turn around`、`go the correct way.`

OCR：`SALA XVI` @ [83, 91)。
STOP：无。
动作：`Turn around`、`go`。
拒绝：`Wall`（asr_motion_word，`Wall→walk`）、`floor`（surface_relation_anchor）、
`wrong way` / `correct way`（direction_correction_phrase）。
查询：`region_cue room`；`object_query doors`；`object_query plaque`。
**特别检查通过**：`Wall` 不是地标；`will see` / `wrong way` / `correct way` /
`floor` 都不是对象查询。

### 5.2 Episode 1697

原文：

> Walk through the room without the red carpet and through the next door into
> the room where there is a red carpet path again. Turn right on the patha nd
> continue on the path and stop in the next doorway, next to a rectangular
> table covered in red cloth.

| ID | 原文 | 类型 | 角色 | 极性 | 属性 | 重复提及 |
| --- | --- | --- | --- | --- | --- | --- |
| lm_1 | `room` | region | passage | + | — | — |
| lm_2 | `red carpet` | object | constraint | **−** | color=`red` | — |
| lm_3 | `next door` | object | passage | + | sequence=`next` | — |
| lm_4 | `room` | region | target | + | — | — |
| lm_5 | `red carpet path` | path | target | + | material=`red carpet` | `path`@[143,147), `path`@[168,172) |
| lm_6 | `next doorway` | object | stop_target | + | sequence=`next` | — |
| lm_7 | `rectangular table` | object | reference | + | appearance=`rectangular` | — |
| lm_8 | `red cloth` | attribute_entity | attribute | + | color=`red` | — |

关系：

- `passage` / `through` → lm_1
- `negative_condition` / `without` / `without the red carpet` → lm_2（subject lm_1）
- `passage` / `through the next door` → lm_3
- `destination` / `into the room` → lm_4
- `containment` / `where` / `where there is a red carpet path` → lm_5（subject lm_4）
- `locative` / `on the path` → lm_5
- `locative` / `in the next doorway` → lm_6
- `locative` / `next to a rectangular table` → lm_7（subject lm_6）
- `covered_with` / `covered in red cloth` → lm_8（subject lm_7）

约束：`negative_condition`，subject=lm_1，target=lm_2。
STOP：present，target=lm_6，relations `in doorway` + `next to table`。
OCR：无。动作：`Walk through`、`Turn right`、`continue on`、`stop in`。
修正：`patha nd → path and`（glued_connectives_split @ [143,151)）。
拒绝：无。
查询：两个 `region_cue room`；`object_query door`；`path_cue red carpet path`；
`object_query doorway`；`object_query table`。否定约束 `red carpet`。
**特别检查通过**：`room where`、`patha nd`、`is`、`far` 都不是对象查询；
`red cloth` 是 table 的 covering attribute，不是独立查询；`red carpet` 只作为否定约束。

### 5.3 Episode 573

原文：

> Walk past the refrigerator and out of the kitchen. Enter the second bedroom
> on the right. Stop near the foot of the bed with a gray comforter.

| ID | 原文 | 类型 | 角色 | 极性 | 属性 |
| --- | --- | --- | --- | --- | --- |
| lm_1 | `refrigerator` | object | passage | + | — |
| lm_2 | `kitchen` | region | source | + | — |
| lm_3 | `second bedroom` | region | target | + | sequence=`second` |
| lm_4 | `bed` | object | stop_target | + | — |
| lm_5 | `gray comforter` | attribute_entity | attribute | + | color=`gray` |

关系：

- `passage` / `past the refrigerator` → lm_1
- `source` / `out of the kitchen` → lm_2
- `direction` / `on the right` → lm_3，value=`right`
- `proximity` / `near the foot of the bed` → lm_4，value=`foot`
- `has_component` / `with a gray comforter` → lm_5（subject lm_4）

STOP：present，target=lm_4；actions 空。
查询：`object_query refrigerator`、`region_cue kitchen`、
`region_cue second bedroom`、`object_query bed`。
拒绝：无（compiler 拒绝 `gray comforter` 为 `attribute_of_host`，见 queries.json）。
**特别检查通过**：`gray comforter` 是属性实体，不成为独立物体查询；
`foot` 是关系值，不是对象。

### 5.4 Episode 1250

原文：

> Exit the dining room through the double doors on the far right. Stop outside
> the doors and wait.

| ID | 原文 | 类型 | 角色 | 极性 | 属性 | 重复提及 |
| --- | --- | --- | --- | --- | --- | --- |
| lm_1 | `dining room` | region | source | + | — | — |
| lm_2 | `double doors` | object | stop_target | + | appearance=`double` | `doors`@[81,86) |

关系：

- `source` / `Exit the dining room` → lm_1（原文动词作 marker）
- `passage` / `through the double doors` → lm_2
- `direction` / `on the far right` → lm_2，value=`far right`
- `locative` / `outside the doors` → lm_2

STOP：present，target=lm_2；actions=`wait`。
查询：`region_cue dining room`、`object_query doors`。
**特别检查通过**：`double doors` 与 `far right` 区分；`far right` 只是方向关系；
重复的 `doors` 合并为一个实体，只有一个 object query。

---

## 6. 四轮验证

### 6.1 第一轮：Schema 与单元测试

`tests/instruction/test_schema.py` 覆盖：

- JSON 序列化 / 反序列化 round-trip，`raw_instruction` 不变
- source_span 精确切片；landmark / attribute / relation / constraint / OCR /
  rejection / segment 全部逐项校验
- 目标与属性绑定；属性 span 必须落在 landmark span 内
- 否定极性、顺序索引、ordering
- uncertain 状态、head 拼写修正必须带 reason
- 非法 JSON、非法枚举、错误 span、未记录 normalization 均被拒绝
- `RejectedCandidate.source_span=None` 只允许 backend 的无来源候选

### 6.2 第二轮：四条 Episode 人工标准答案对照

命令：

```bash
PYTHONPATH=src python scripts/parse_instruction_diagnostics.py --all \
    --out-dir output/sgld_diagnostics_final
```

| 指标 | 625 | 1697 | 573 | 1250 |
| --- | --- | --- | --- | --- |
| Schema 合法 | 100% | 100% | 100% | 100% |
| source_span 可追溯 | 100% | 100% | 100% | 100% |
| 核心目标召回 | 100% | 100% | 100% | 100% |
| 地标 Precision | 100% | 100% | 100% | 100% |
| 属性准确率 | 100% | 100% | 100% | 100% |
| 关系准确率 | 100% | 100% | 100% | 100% |
| 否定识别 | 100% | 100% | 100% | 100% |
| 顺序准确率 | 100% | 100% | 100% | 100% |
| OCR 独立 | 100% | n/a | n/a | n/a |
| STOP 目标 | n/a（无 STOP） | 100% | 100% | 100% |
| 无效物体查询 | 0 | 0 | 0 | 0 |
| 无来源地标 | 0 | 0 | 0 | 0 |
| 禁止查询命中 | 0 | 0 | 0 | 0 |

机器可读结果：`output/sgld_diagnostics_final/summary.json`；16 个 gate 全部
`PASS`，`all_passed=true`。

指标口径说明（避免“降低标准”的误读）：

- **核心目标召回**：用户给定的每 Episode core 地标（head + type）全部命中。
- **Landmark Precision**：分母是本轮人工 `acceptable` 集合（含合法的 region /
  attribute entity），脚本同时输出 `unexpected` 列表；当前四条均为空。
- **属性 / 关系 / 否定 / 顺序 / STOP / 动作**：逐条对照用户给定的人工标准项，
  脚本同时输出 `missing` / `unexpected`；当前为空。
- **禁止查询**：只检查 `object_query`，因为 `path_cue` 合法地包含
  `red carpet path`；区域 cue 与 OCR 不参与对象查询检查。

### 6.3 第三轮：对抗性测试

`tests/instruction/test_decomposer.py` / `test_query_compiler.py` 中的专门用例：

| 场景 | 用例 | 结果 |
| --- | --- | --- |
| 同一目标多次出现 | `Go to the couch, then continue to the couch and stop.` | 两个 landmark，一个去重后的 detector query |
| 否定 + 肯定同时出现 | `... without the red rug ... stop on the red rug.` | 两个 rug，一负一正；只有正 rug 进 query |
| 颜色与物体错位 | `red chair` + `blue table` | 属性分别绑定，不串位 |
| 多个空间关系 | `Stop on the mat next to the double doors in the hallway.` | `on` / `next to` / `in` 全部保留 |
| 属性与独立物体混淆 | `bed with a gray comforter` | comforter 为 attribute_entity，不查询 |
| 拼写错误 | `refridgerator` → `refrigerator` | 原始 span 保留，normalized_phrase + reason |
| 没有明确目标 | `Enter the room.` | 只有 region cue，无 object query |
| ASR 动作词 | `Wall through ...` | `Wall` 拒绝并记录 `asr_motion_word` |
| 粘连连接词 | `patha nd` | 只恢复 `path`，不产生 `patha nd` 地标 |
| backend 幻觉 | backend 提议 `purple elephant` | `source_span=None` 拒绝，不进入地标 |
| backend 非法类型 | `landmark_type="spaceship"` | 变为 uncertain，不进入 query |
| backend 失败 | 抛异常 | 回退确定性 backend，导航不会因 backend 崩溃 |
| backend 只给 surface | 只返回 `floor` | 触发确定性回退，不产生空解析 |
| 否定 STOP | `Do not stop before the window.` | STOP 被忽略，window 不是 constraint |

### 6.4 第四轮：独立审查

逐项复核结果：

- **没有修改 C 组**：`git diff HEAD --` 对 8 个受保护文件全部为空；
  `git status` 只有新增文件。
- **没有改变原始 Prompt**：SGLD 不 import `lightnav.habitat` / `lightnav.memory`，
  不构造 Prompt 文本，不写 `prompt_diagnostics`。
- **没有调用外部 API**：源码无 `requests` / `urllib` / `socket` / `openai` /
  `http(s)://`；只使用标准库。
- **没有增加无必要的模型调用**：默认 backend 是纯规则；`LandmarkDecomposer`
  不会加载任何模型；`CallableBackend` 只在调用方注入时执行。
- **没有把解析结果注入导航策略**：`lightnav/instruction/` 没有被任何运行时
  模块 import；测试 `test_new_modules_do_not_import_the_navigation_runtime`
  用 AST 检查 import 根集合。
- **不存在未经原文验证的地标**：schema 强制 `raw[source_span] == source_text`；
  每个 Episode 的 `unsourced_landmarks = 0`。

---

## 7. pytest 与 Ruff

### 7.1 pytest

```bash
PYTHONPATH=src python -m pytest tests/instruction -q
# 85 passed

PYTHONPATH=src python -m pytest -q -m "not gpu"
# 1434 passed, 1 failed, 15 skipped, 99 subtests passed
```

唯一的全仓失败是 **既有** RGM 测试
`tests/memory/test_rgm_place.py::RGMPlaceTests::test_initial_reference_and_global_ambiguity`：
测试期望 `unresolved_competing_candidate`，而
`src/lightnav/memory/place_verification.py:141` 在该状态下返回
`ambiguous_global_candidates`。两个文件最后修改都在 `d17cf64`，且
`lightnav.instruction` 没有被该测试或任何 `tests/memory` 用例 import；与本轮
新增文件无关。没有为了让全仓变绿而修改既有测试或 RGM 代码。

### 7.2 Ruff

```bash
python -m ruff check src/lightnav/instruction tests/instruction \
    scripts/parse_instruction_diagnostics.py
# All checks passed!
```

全仓 `ruff check .` 仍有 205 个既有问题（主要是既有 scripts 的 import 排序），
**新增文件路径不在其中**。没有为了让全仓 Ruff 变绿而改动其他文件。

---

## 8. 与 C 组的文件级隔离证明

新增文件（唯一改动）：

```text
src/lightnav/instruction/__init__.py
src/lightnav/instruction/schema.py
src/lightnav/instruction/landmark_decomposer.py
src/lightnav/instruction/query_compiler.py
scripts/parse_instruction_diagnostics.py
tests/instruction/test_schema.py
tests/instruction/test_decomposer.py
tests/instruction/test_query_compiler.py
docs/INSTRUCTION_DECOMPOSITION.md
```

隔离证据：

1. `git status --porcelain` 只有 4 个未跟踪路径（`docs/INSTRUCTION_DECOMPOSITION.md`、
   `scripts/parse_instruction_diagnostics.py`、`src/lightnav/instruction/`、
   `tests/instruction/`），没有任何 `M` / `D` / `R`。
2. 8 个 C 组受保护文件的 SHA-256 与 `HEAD` blob 逐字节一致（已实际比对）；
   `git diff HEAD --` 为空。
3. `src/lightnav/instruction/*.py` 的 import 只有标准库和
   `lightnav.instruction.*`，没有 `lightnav.memory` / `lightnav.habitat` /
   `torch` / `transformers` / `habitat_sim` / 网络库。
4. 运行 `scripts/parse_instruction_diagnostics.py` 不会启动 GPU、Habitat、
   server 或模型；只读 `git` 状态并写 `output/`。
5. 本模块没有修改 C 组配置、`once_per_object`、L1/L3 选择器、官方 Prompt、
   动作解码、STOP、OVF 或 ICVP。

---

## 9. 尚未解决的问题

1. **88 Episode 原始结果不在本机**：无法独立复核 SR/SPL/nDTW/NE 的逐 Episode
   计算；本机只能确认基线 commit 与 tag。建议在实验机上把
   `memory_admission_c_88_fixed_20261129_231224/summary.json` 及配置归档到
   可追溯位置，并把该 88 Episode 启动器入库。
2. **Qwen3.5-4B backend 未接入**：没有已验证 loader 与本地权重。接口已就绪，
   下一步只需注入一个 `CallableBackend`；本模块不做模型下载或类猜测。
3. **SGLD 已提供默认关闭的运行时查询接入**：见
   `docs/SGLD_RUNTIME_INTEGRATION.md`。开关关闭时完全保留原 C 组查询；
   开启时只改写可安全锚定的地标查询，不改变完整指令、Prompt 模板、L1/L3
   预算、选择阈值、检索频率或动作行为。仍未进行 88 Episode 导航评测。
4. **单 STOP 条件**：`stop_condition` 目前只保留最后一个 STOP 子句；多 STOP
   指令（“stop here, then stop there”）需要扩展为列表。
5. **英文规则**：tokenizer / closed-class lexicon / 关系短语目前是英文；其他
   语言会大量落入 unknown/uncertain（安全，但召回下降）。
6. **OCR 启发式**：引号文本与 `saying/reading/labeled` 后的大写标签支持；
   无引号、非大写的 OCR 文本不会自动识别，需要后续 OCR 或 backend 提供。
7. **拼写修正保守**：只在 head 未知且编辑距离 1 的候选唯一时修正；`rum`
   这类同时接近多个词的输入保持 uncertain，不强行修正。
8. **区域 cue 同名不合并**：两个 `room` 会保留两个 region cue；这是有意为之
   （不同房间不能被合并），但下游需要按 landmark_id 而不是文本去重。
9. **关系中的 `preposition` 可能是动词 marker**：例如
   `source` / `Exit the dining room` 的 marker 是 `exit`。它是原文动词，不是
   发明的介词；下游若严格要求介词，需要按 relation_type 区分。

---

## 10. 复现命令

```bash
# 1. 只读检查
git rev-parse --show-toplevel
git branch --show-current
git log -1 --format='%H %s'
git status --porcelain
git tag -n99 -l baseline-memory-admission-c-88-sr76.14

# 2. 单测
PYTHONPATH=src python -m pytest tests/instruction -q

# 3. 四条 Episode 的完整解析与指标
PYTHONPATH=src python scripts/parse_instruction_diagnostics.py --all \
    --out-dir output/sgld_diagnostics_final

# 4. 任意文本的即时解析（打印 parse JSON + queries JSON）
PYTHONPATH=src python scripts/parse_instruction_diagnostics.py \
    --instruction "Walk past the red chair and stop near the table."

# 5. Ruff
python -m ruff check src/lightnav/instruction tests/instruction \
    scripts/parse_instruction_diagnostics.py
```
