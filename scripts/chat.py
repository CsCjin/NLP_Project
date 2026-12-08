import argparse
import sys

from my_rag.core.rag_chain import RAGChain, build_rag_chain


def print_answer(chain: RAGChain, question: str) -> None:
    try:
        response = chain.ask(question) # 调用rag_chain.py中的RAGChain类，chain可以看做是一个已经构筑好的对象
    except Exception as exc:
        print(f"请求失败：{exc}", file=sys.stderr)
        return

    print(f"\n{response.answer}\n") # 调用RAGChain类的answer属性
    if response.graph_used and response.graph_seeds:
        print(f"图谱实体：{', '.join(response.graph_seeds)}")
    if not response.sources:
        return

    print("来源：")
    seen: set[str] = set() # 创建一个空集合，元素类型为字符串，
    for document in response.sources:
        key = document.metadata.get("url") or document.metadata.get("source")
        if not key or key in seen:
            continue # 去重/去空
        seen.add(key)
        title = document.metadata.get("title") or "未知标题"
        print(f"- {title}: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain 文档问答") # 创建一个命令栏解析器对象
    parser.add_argument("question", nargs="?", help="只问一个问题后退出") # 添加参数
    graph_group = parser.add_mutually_exclusive_group()
    graph_group.add_argument(
        "--graphrag",
        action="store_true",
        help="强制启用 GraphRAG 语义图检索",
    )
    graph_group.add_argument(
        "--no-graphrag",
        action="store_true",
        help="关闭 GraphRAG，仅使用 baseline 检索",
    )
    parser.add_argument(
        "--graph-query-expansion",
        action="store_true",
        help="使用图实体扩展 hybrid 检索 query",
    )
    parser.add_argument(
        "--citation-repair",
        action="store_true",
        help="对最终答案执行 claim 级引用校验与修复",
    )
    parser.add_argument(
        "--citation-retry",
        action="store_true",
        help="引用修复发现无证据 claim 时补充检索一次",
    )
    args = parser.parse_args() # 解析对象

    use_graphrag = (
        True
        if args.graphrag
        else False
        if args.no_graphrag
        else None
    )

    print("正在加载模型和索引...")
    try:
        chain = build_rag_chain(
            use_graphrag=use_graphrag,
            graph_query_expansion=args.graph_query_expansion,
            use_citation_repair=args.citation_repair,
            use_citation_retry=args.citation_retry,
        )
    except Exception as exc:
        print(f"初始化失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.question: # 单次问答模式
        print_answer(chain, args.question)
        return

    print("输入问题开始问答，输入 exit/quit/q 退出。")
    while True: # 循环问答模式，调出词为exit, quit, q（不区分大小写），用户强行关闭循环也可以
        try:
            question = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        print_answer(chain, question)


if __name__ == "__main__":
    main()
