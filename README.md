# My RAG：LangChain 文档智能问答（GraphRAG Routing Baseline）

> 版本：`v3.1-graphrag-routing`  
> 基线日期：2026-12-07  
> 当前版本 tag：`graphrag-routing-v1.1`  
> 归档的不含 GraphRAG 版本 tag：`baseline-no-graphrag-v1`

本仓库是一个基于 LangChain 官方文档的 RAG 问答系统。当前版本在原有
Router → Hybrid → Rerank → 结构图扩展 → LLM 的链路上，新增了：

- **GraphRAG 路由**：只把“实体明确、关系复杂、答案跨 section/页面”的问题
  送入图检索；
- **图候选重排**：用实体图给 hybrid 候选打 `graph_boost`，并选出
  `graph_selected` 候选进入最终 rerank 池；
- **统一评测集 `qa_set_v2.jsonl`**：118 条，覆盖旧评测集和此前缺失的问题类型；
- **可复现的 baseline 对比**：归档版本 `baseline-no-graphrag-v1` 与启用
  GraphRAG 的 `graphrag-routing-v1` 使用同一套评测设置。

当前 GraphRAG 路由子集（18 条）的检索结果：

| 指标 | Baseline | GraphRAG | Delta |
|---|---:|---:|---:|
| Hit@5 | 0.7222 | **0.8333** | +0.1111 |
| MRR@5 | 0.4370 | **0.5481** | +0.1111 |
| Recall@5 | 0.4491 | **0.5046** | +0.0556 |
| nDCG@5 | 0.3672 | **0.4261** | +0.0589 |

其余 100 条 `default` / `self_query` 路由与 baseline 完全相同，因此总体
118 条上的增量约为：

```text
Hit@5     +0.0169  (2/118)
MRR@5     +0.0169
Recall@5  +0.0085
nDCG@5    +0.0090
```

---

## 1. 总体架构

### 1.1 离线索引

```text
Markdown 文档
  → loader.py：frontmatter + doc_type / platform
  → splitter.py：标题切分 + 递归切分 + parent/section 元数据
  → 去重
  ├─ Chroma 主向量库（data/vector_store）
  ├─ chunk_catalog + BM25 cache（data/cache/chunk_catalog.pkl）
  └─ GraphRAG（data/graphrag）
       → section units：按 (doc_id, parent_id, section_index) 合并 chunk
       → 实体/关系抽取：heuristic 或 LLM(DeepSeek JSON)
       → 实体归一化：别名、compact name、保守模糊合并
       → 语义图：Entity + Section + MENTIONED_IN + 语义关系
       → 本地持久化：graph.pkl / JSONL / manifest
       → 实体向量库：Chroma entity_vector_store（top 20k 实体）
```

### 1.2 在线问答

```text
用户问题
  → router.py
      ├─ self_query：URL / 标题 / 平台 / doc_type / 排除条件（保持不变）
      ├─ graphrag：实体清楚 + 关系/多跳/跨 section 线索
      └─ default：普通 hybrid
  → graphrag 分支
      → linker.py：query → 实体种子
      → local_search.py：图邻域 → section 候选
      → graph_boost：给 hybrid 候选打图实体支持分
  → hybrid.py：BM25 0.3 + dense 0.7
  → 粗排 rerank
  → 兄弟 chunk 合并
  → 最终 rerank 池：
      原始命中 + 合并父块 + 结构图扩展 + graph_selected + GraphRAG 候选
  → 最终 rerank（含 graph_boost）→ 按 URL 去重 → top-k
  → document_graph.py：结构图 context 扩展
  → context rerank top 8
  → rag_chain.py：Prompt + DeepSeek + 语言一致性保护
```

GraphRAG 不是在所有问题上启用，也不是简单地把图 section 塞进上下文。
当前实现的核心是：

1. **图路由**决定是否值得启用图；
2. **图实体支持分**用于提升 hybrid 候选；
3. **图候选**只作为少量补充，最终仍由 Cross-Encoder 决定顺序。

---

## 2. 代码结构

```text
src/my_rag/
├── config.py                 # PROJECT_ROOT / DOCS_DIR / VECTOR_STORE_DIR / GRAPHRAG_DIR
├── cli.py                    # 主向量库构建入口
├── pipeline.py               # 加载 → 去重 → 嵌入 → Chroma → catalog/BM25 cache
├── ingestion/
│   ├── loader.py             # frontmatter、doc_type、platform
│   └── splitter.py           # 标题切分、递归切分、doc_id/parent_id
├── model/
│   ├── embedding.py          # Yuan-embedding-2.0-en（CUDA）
│   ├── llm.py                # DeepSeek Chat
│   └── reranker.py           # bge-reranker-v2-m3 + doc_type 惩罚 + graph_boost
├── core/
│   ├── vector_store.py       # Chroma 建库/加载（本地持久化）
│   ├── retriever.py          # 普通检索、Self-query
│   ├── router.py             # 元数据路由 + GraphRAG 路由入口
│   ├── graph_router.py       # 实体/关系/跨页/单点事实等路由特征
│   ├── chunk_catalog.py      # 去重 catalog、BM25、兄弟合并、缓存
│   ├── hybrid.py             # BM25 + dense 融合、两阶段 rerank、图候选融合
│   ├── document_graph.py     # Page/Section/Chunk 结构图与 context 扩展
│   └── rag_chain.py          # 生产 RAGChain
└── graphrag/
    ├── schema.py             # 实体/关系类型、SectionUnit、归一化工具
    ├── sections.py           # section 抽取单元、去重、chunk 溯源、SectionIndex
    ├── prompts.py            # LLM 抽取与 query 分析 prompt
    ├── extractor.py          # HeuristicExtractor / LLMExtractor + 断点续跑
    ├── resolver.py           # 实体归一化、别名合并、关系聚合
    ├── graph_store.py        # NetworkX MultiDiGraph + JSONL/pickle/manifest
    ├── entity_vector_store.py# 本地 Chroma 实体向量库
    ├── linker.py             # query → 实体种子、query expansion
    ├── local_search.py       # 图邻域、graph_boost、graph_selected
    └── service.py            # build_graph_retriever / graphrag_available

scripts/
├── build_index.py
├── rebuild_index_v2.py
├── build_graph_index.py      # GraphRAG 离线构建
├── build_eval_set_v2.py      # 旧 62 条 + 新 56 条 → qa_set_v2.jsonl
└── chat.py                   # 终端问答（默认自动启用 GraphRAG）

tests/
├── test_GraphRAG.py          # 离线单元检查
├── test_GraphRAG_Router.py   # v2 路由评测
├── test_GraphRAG_Retrieval.py# baseline vs GraphRAG 检索对比
├── test_RetrievalEval.py    # 一键检索回归（current/baseline/both）
├── test_retriever.py
├── test_SelfQuery.py
├── test_RouterQuery.py
├── test_RouterQuery_v2.py
├── test_AnswerGeneration.py
├── test_FinalPipeline.py
└── evaluation/
    ├── qa_set.jsonl          # 旧 62 条（历史基线）
    ├── qa_set_v2.jsonl       # 统一 118 条评测集
    ├── title_catalog.json
    └── test_graphrag/
        ├── router_v3_report.json / .md
        └── retrieval_comparison.json / .md
```

---

## 3. GraphRAG 技术实现

### 3.1 设计原则

1. **轻量自建**：不依赖 Microsoft GraphRAG 包，复用 NetworkX、DeepSeek、
   Yuan embedding 和 bge-reranker。
2. **section-level**：以 `(doc_id, parent_id, section_index)` 为抽取单元，
   比 chunk 级少约 3 倍调用。
3. **可溯源**：每个实体/关系保存 `section_ids`、`chunk_hashes`、URL、标题路径。
4. **可增量**：抽取按 `unit_id` 写入 JSONL checkpoint，支持断点续跑。
5. **路由优先**：只对适合图检索的问题启用 GraphRAG，避免全量噪声。

### 3.2 Section 抽取单元

`graphrag/sections.py`：

- 按 `(doc_id, parent_id, section_index)` 合并 chunk；
- 按 `chunk_index` 排序、按 `content_hash` 去重；
- 跳过过短或导航型 section；
- 相同正文跨 Python/JavaScript 去重，保留全部物理 `section_ids`；
- `SectionIndex` 提供 `by_unit_id`、`by_section_id`、`by_doc_id`，
  持久化为 `sections.jsonl`。

### 3.3 图 schema

实体类型：

```text
product | api | concept | configuration | task | error | integration | other
```

关系类型：

```text
PART_OF | USES | REQUIRES | CONFIGURES | RETURNS | EXTENDS
ALTERNATIVE_TO | DEPRECATED_BY | CAUSES | SOLVED_BY | RELATED_TO
```

图节点：

- 实体节点：`entity_id`、`name`、`type`、`description`、`aliases`、
  `platforms`、`mention_count`
- Section 节点：`section_id`、`unit_id`、`doc_id`、`parent_id`、
  `url`、`title`、`headings`、`doc_type`、`platform`

图边：

- `Entity --MENTIONED_IN--> Section`
- `Entity --RELATION_TYPE--> Entity`

### 3.4 抽取模式

**heuristic**（当前基线）：

- 标题、反引号代码标识符、CamelCase/snake_case、环境变量、CLI flag、产品名；
- 无 API 成本，用于冷启动和回归验证。

**llm**（推荐生产质量）：

- `deepseek-chat`，严格 JSON；
- 最多 10 实体/12 关系，关系必须带 evidence；
- 支持 `response_format`、schema 校验、失败重试、JSONL 断点续跑；
- 已在 3 个 section 上验证，全量尚未执行。

构建命令：

```powershell
python scripts/build_graph_index.py --mode heuristic
python scripts/build_graph_index.py --mode llm --limit-sections 20 --workers 4
python scripts/build_graph_index.py --mode llm --workers 4
```

### 3.5 实体归一化

`graphrag/resolver.py`：

1. `normalize_name` 统一大小写、反引号、空白和标点，保留代码标识符；
2. `compact_name` 去掉 `_ - . /` 和空格；
3. 同名实体跨类型合并，按 `mention_count + 类型优先级` 选择主类型；
4. 别名并查集合并；
5. 保守模糊合并：同前缀、长度接近、`SequenceMatcher >= 0.93`；
6. 关系端点映射到实体 ID，聚合 `weight`、`section_ids`、evidence。

### 3.6 本地持久化

```text
data/graphrag/
├── sections.jsonl
├── extractions_heuristic.jsonl
├── entities.jsonl
├── relations.jsonl
├── graph.pkl
├── manifest.json
└── entity_vector_store/      # Chroma 本地实体向量库
```

主向量库 `data/vector_store` 和实体向量库都使用 Chroma
`persist_directory`，重启后直接加载，不重新嵌入。

### 3.7 GraphRAG 路由

`core/graph_router.py` 使用确定性特征，不调用 LLM：

| 特征 | 作用 |
|---|---|
| `entities` | 从 `data/graphrag/entities.jsonl` 加载实体名/别名并匹配 query |
| `relation` | 关系/对比/生命周期/流程/架构/依赖等线索 |
| `cross_page` | 跨 section、pipeline、architecture、end-to-end 等线索 |
| `comparison` | 区别/差异/对比/difference/compare/versus |
| `single_fact` | 默认值/参数/字段/版本号/精确值 |
| `ui` | 点击/按钮/Playwright/Playground 等 |
| `global_summary` | 总结/概述/整体/主要主题 |
| `vague` | “这个怎么用”“报错了”等模糊问法 |
| `code_generation` | 写示例/实现/完整代码 |
| `pricing` | 价格/计费/配额/限额 |

路由顺序：

```text
1. 元数据信号（URL/标题/平台/doc_type/排除）→ self_query（保持不变）
2. 全局总结 / UI / 代码生成 / 价格 / 单点事实 / 模糊 → default
3. 显式对比 → default（评测显示图 boost 会偏向其中一侧）
4. 实体 + 关系/跨页得分 >= 4 → graphrag
5. 其他 → default
```

GraphRAG 路由会输出 `reason` 和 `features`，便于评测和调试。

### 3.8 实体链接

`graphrag/linker.py`：

1. 先做精确/别名匹配；如果命中 2 个以上实体，跳过 LLM，直接用实体名
   构造英文检索 query；
2. 否则中文 query 调用一次 DeepSeek，输出英文 query + 显式实体名；
3. BM25 + 本地实体 Chroma 检索；
4. 合并 exact / BM25 / vector 分数，过滤通用实体，输出 top 3~5 个种子。

### 3.9 图局部检索与 graph_boost

`graphrag/local_search.py`：

- 从实体种子出发 BFS 1~2 跳；
- 关系权重：`PART_OF/USES` 1.0，`REQUIRES/CONFIGURES` 0.9~0.95，
  `RELATED_TO` 0.35；
- 每跳衰减 `0.65`；高度数实体做 hub 惩罚；
- section 得分按 `score * 1/(1+log(1+section_count))` 累加，避免
  LangChain 这类超级实体淹没结果；
- `annotate_documents` 给 hybrid 候选打 `graph_boost`：
  - 图实体支持分；
  - 页面标题与 query 实体精确匹配加分；
  - 中文且未显式问 JavaScript 时，Python 页面小幅加分；
- `select_documents` 选出 `graph_selected` 候选进入最终 rerank 池；
- 图候选 Document 带 `graph_boost`、`graph_selected`、
  `graph_support_entities`。

### 3.10 与 hybrid / reranker 融合

`core/hybrid.py` 新增：

```text
graphrag_documents       # 独立图候选（少量，默认 4）
graph_booster            # 图 boost / graph_selected
graph_boost_k            # 从 hybrid 候选中选多少个图支持候选，默认 10
graph_boost_weight       # reranker 中 graph_boost 的权重，默认 0.35
```

最终 rerank 池：

```text
原始 coarse 命中
+ 兄弟 chunk 合并块
+ 结构图扩展块
+ graph_selected（图支持分最高的 hybrid 候选）
+ GraphRAG 独立候选
→ Cross-Encoder rerank + 0.35 * graph_boost
→ URL 去重 → top-k
```

`model/reranker.py` 的 `DocTypePenalizedReranker` 增加
`graph_boost_weight`，只对带 `graph_boost` 的文档生效；baseline 路径的
权重为 0，因此不受影响。

### 3.11 开关

- 库默认：`RAGChain(use_graphrag=False)`，保证旧代码可复现；
- CLI：`scripts/chat.py` 默认 `use_graphrag=None`，检测到
  `data/graphrag/manifest.json` 时自动启用；
- 强制开启：`--graphrag`；
- 强制关闭：`--no-graphrag`；
- 查询扩展：`--graph-query-expansion`。

---

## 4. 评测集 v2

### 4.1 规模与覆盖

`tests/evaluation/qa_set_v2.jsonl`：118 条 = 旧 62 条 + 新 56 条。

新增覆盖：

- LangGraph core / Graph API / persistence / interrupt / subgraph / time travel
- API reference（Smith API）
- integrations / providers / vector stores
- migration / versioning / changelog
- 真实 troubleshooting / common errors
- self-hosted / deployment
- global summary
- multi-hop / cross-page relationship
- comparison
- UI / single fact / vague / multi-turn / near-domain unanswerable
- code generation / pricing / doc_type / exclusion / platform filter

其中多轮上下文题 7 条，包含：

```text
conversation_id
turn_index
is_follow_up
conversation_context
standalone_question
```

`standalone_question` 是用于检索评测的“已消解指代”问题；
`conversation_context` 用于后续生成评测。当前 RAGChain 还没有真正的
多轮 query rewrite，因此多轮题暂时是 oracle-rewrite 评测。

### 4.2 字段对齐

旧数据和新数据统一包含：

```text
id, question, reference_answer, relevant_urls, type, question_type,
doc_area, answer_scope, graph_required, language, answerable,
expected_filter, expected_router, legacy_expected_router, route_reason,
must_keep_terms, rewrite_required, source_title,
citation_required, expected_refusal, expected_refusal_reason,
evidence_sections, difficulty, conversation_context, conversation_id,
turn_index, is_follow_up, standalone_question,
expected_clarification, evaluation_focus
```

`review_status` 字段已删除：当前评测数据已完成审核。

当前路由分布：

```text
default    75
graphrag   18
self_query 25
```

### 4.3 路由结果

```text
total: 118
accuracy: 1.0000
default:    75/75
graphrag:   18/18
self_query: 25/25
```

> 这是规则覆盖验证，不代表未知问法的泛化准确率。

### 4.4 Baseline vs GraphRAG

只评测会受 GraphRAG 影响的 18 条 graphrag 路由；其余 100 条路由与 baseline
完全一致。使用同一套 `candidate_k=50, coarse_k=6, final_k=5` 设置：

| 指标 | Baseline | GraphRAG | Delta |
|---|---:|---:|---:|
| Hit@5 | 0.7222 | **0.8333** | +0.1111 |
| MRR@5 | 0.4370 | **0.5481** | +0.1111 |
| Recall@5 | 0.4491 | **0.5046** | +0.0556 |
| nDCG@5 | 0.3672 | **0.4261** | +0.0589 |

- 提升案例：q001、q073
- 无退化案例
- 18 条 top5 均发生变化
- 独立图候选命中率只有 0.3333，主要收益来自
  **graph_boost + graph_selected**，而不是独立图候选。
- 新增多轮题 q114/q115 仍未命中目标页面，说明多轮 query rewrite
  是下一步需要补的能力。

### 4.5 复现

```powershell
# 一键检索回归（推荐日常使用）
python tests/test_RetrievalEval.py
python tests/test_RetrievalEval.py --mode both
python tests/test_RetrievalEval.py --mode baseline --limit 20

# 路由评测
python tests/test_GraphRAG_Router.py

# baseline vs GraphRAG 检索对比
python tests/test_GraphRAG_Retrieval.py `
  --candidate-k 50 --coarse-k 6 `
  --graph-candidate-k 4 --graph-boost-k 10 --graph-boost-weight 0.35

# 离线单元检查
python tests/test_GraphRAG.py
```

一键脚本默认使用生产检索参数：

```text
candidate_k=50
coarse_k=20
final_k=max(--k)
```

如果要复现 GraphRAG 对比报告中的更快评测设置：

```powershell
python tests/test_RetrievalEval.py --mode both --coarse-k 6
```

报告：

```text
tests/evaluation/test_graphrag/router_v3_report.json / .md
tests/evaluation/test_graphrag/retrieval_comparison.json / .md
tests/evaluation/test_retrieval_oneclick/retrieval_report.json / .md
```

---

## 5. 归档与版本

```text
baseline-no-graphrag-v1   归档的无 GraphRAG 版本
graphrag-routing-v1       当前 GraphRAG 路由版本
```

baseline 版本可通过 tag 检出；当前版本在相同评测集上优于 baseline
（graphrag 路由子集 Hit@5 0.8333 vs 0.7222，无退化案例）。

---

## 6. 当前限制

- `data/graphrag` 仍是 heuristic 图，LLM 全量图尚未构建；
- graph_boost 对复杂对比题会偏向其中一侧，因此显式对比路由回 baseline；
- q010（Subagents 页面级召回）仍未修复；
- 独立图候选命中率低（0.3333），GraphRAG 的主要价值是给 hybrid 候选重排；
- 多轮题目前使用 oracle `standalone_question` 评测，RAGChain 还没有真正的多轮 query rewrite；
- 评测仍以页面级 URL 为主，缺少人工 evidence section 标注；
- 62+56 条评测集仍偏小，路由 1.0 是规则覆盖而非泛化保证。

后续优先事项：

1. 用 `--mode llm` 构建 100~200 section 试点图，替换 heuristic 图；
2. 为多跳/跨页题补充 evidence section 标注，增加 section-level recall；
3. 继续降低 GraphRAG 查询延迟（当前 graph route 额外实体链接 + rerank）；
4. 在 LLM 图上重新跑 qa_set_v2，确认对比题是否重新适合 graph 路由。

---

## 7. 依赖

- Python 3.12，`uv`
- `langchain-core` / `langchain-chroma` / `chromadb`
- `sentence-transformers` / `torch`（CUDA）
- `langchain-deepseek`
- `networkx`
- `scikit-learn`
- `IEITYuan/Yuan-embedding-2.0-en`
- `BAAI/bge-reranker-v2-m3`
- `deepseek-chat`
