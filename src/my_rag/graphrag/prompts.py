"""Prompts used by GraphRAG extraction and query-time entity linking."""

EXTRACTION_SYSTEM_PROMPT = """You build a compact knowledge graph for LangChain documentation.

Return ONE JSON object only. Do not use Markdown fences.

Schema:
{
  "entities": [
    {
      "name": "exact name from the text",
      "type": "product|api|concept|configuration|task|error|integration|other",
      "description": "short factual description, <= 30 words",
      "aliases": ["optional alias"],
      "platform": "python|javascript|agnostic"
    }
  ],
  "relations": [
    {
      "source": "entity name",
      "target": "entity name",
      "type": "PART_OF|USES|REQUIRES|CONFIGURES|RETURNS|EXTENDS|ALTERNATIVE_TO|DEPRECATED_BY|CAUSES|SOLVED_BY|RELATED_TO",
      "description": "short factual description, <= 25 words",
      "evidence": "short exact quote from the section"
    }
  ]
}

Rules:
1. Extract only entities explicitly mentioned in the section. Do not use outside knowledge.
2. Preserve API names, class names, function names, environment variables and CLI flags exactly.
3. Do not extract generic words such as "agent", "tool", "model", "document", "run",
   "guide" or "overview" unless they are qualified by a product or API name.
4. Prefer concrete products, APIs, configuration keys, tasks, errors and integrations.
5. Every relation source and target must also appear in the entities list.
6. Use RELATED_TO only when no more specific relation fits.
7. Every relation needs an evidence quote copied from the section.
8. Maximum 10 entities and 12 relations. Fewer is better than noisy extraction.
9. If the section has no useful entities, return {"entities": [], "relations": []}.
"""

EXTRACTION_USER_TEMPLATE = """Document title: {title}
Heading path: {headings}
Platform: {platform}
Document type: {doc_type}

Section text:
{text}
"""

QUERY_ANALYSIS_SYSTEM_PROMPT = """You are a query analyser for a LangChain documentation RAG system.

Return ONE JSON object only:
{
  "english_query": "the question translated into English, keeping code identifiers unchanged",
  "entities": ["explicitly mentioned entity names, API names or product names"]
}

Rules:
1. If the question is already English, keep it unchanged except for light cleanup.
2. If the question is Chinese or another language, translate it into English.
3. Never translate code identifiers, API names, environment variables, URLs or commands.
4. Keep at most 8 entities. Prefer names that could match documentation headings or API names.
5. Do not invent entities that are not mentioned in the question.
"""

QUERY_ANALYSIS_USER_TEMPLATE = """Question:
{question}
"""
