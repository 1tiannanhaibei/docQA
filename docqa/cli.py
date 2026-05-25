"""交互式命令行入口。"""

import sys
import os
from .config import Config, set_config
from .pipeline import DocQA

try:
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
except ImportError:
    console = None


def _print(text: str, style: str = ""):
    if console:
        if style == "bold green":
            console.print(text, style="bold green")
        elif style == "bold blue":
            console.print(text, style="bold blue")
        elif style == "bold yellow":
            console.print(text, style="bold yellow")
        elif style == "bold red":
            console.print(text, style="bold red")
        else:
            console.print(text)
    else:
        print(text)


def _run_cli():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        api_key = input("请输入 DeepSeek API Key:\n> ").strip()
        if not api_key:
            _print("API Key 不能为空", "bold red")
            sys.exit(1)

    set_config(Config(api_key=api_key))
    docqa = DocQA()

    _print("=" * 50, "bold blue")
    _print("  DocQA - 长文档问答工具", "bold blue")
    _print("  基于 DeepSeek-V4 API", "bold blue")
    _print("=" * 50, "bold blue")
    _print("")
    _print("命令:", "bold yellow")
    _print("  /load <pdf路径>     加载并索引 PDF 文档")
    _print("  /ask  <问题>         向文档提问")
    _print("  /search <关键词>     检索相关片段")
    _print("  /reset              重置对话和索引")
    _print("  /history            查看对话历史")
    _print("  /clear              清空对话历史")
    _print("  /exit               退出")
    _print("")

    while True:
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            _print("\n再见！", "bold green")
            break

        if not cmd:
            continue

        if cmd == "/exit":
            _print("再见！", "bold green")
            break

        elif cmd == "/reset":
            docqa.reset()
            _print("✓ 已重置", "bold green")

        elif cmd == "/clear":
            docqa.reset_conversation()
            _print("✓ 对话历史已清空", "bold green")

        elif cmd.startswith("/load"):
            path = cmd[len("/load"):].strip().strip('"')
            if not path:
                _print("用法: /load <pdf路径>", "bold red")
                continue
            if not os.path.exists(path):
                _print(f"文件不存在: {path}", "bold red")
                continue
            _print(f"正在加载: {path} ...", "bold yellow")
            try:
                count = docqa.load_pdf(path)
                _print(f"✓ 已索引 {count} 个文本块", "bold green")
            except Exception as e:
                _print(f"加载失败: {e}", "bold red")

        elif cmd.startswith("/search"):
            query = cmd[len("/search"):].strip()
            if not query:
                _print("用法: /search <关键词>", "bold red")
                continue
            results = docqa.search(query)
            if not results:
                _print("未找到相关片段", "bold yellow")
            else:
                for r in results:
                    _print(f"\n--- 第{r['page']}页 (相关度: {r['score']}) ---", "bold blue")
                    _print(r["text"][:300])

        elif cmd.startswith("/ask"):
            question = cmd[len("/ask"):].strip()
            if not question:
                _print("用法: /ask <问题>", "bold red")
                continue
            _print("思考中...", "bold yellow")
            try:
                answer = docqa.ask(question)
                _print("")
                if console:
                    console.print(Markdown(answer))
                else:
                    _print(answer)
                _print("")
            except Exception as e:
                _print(f"请求失败: {e}", "bold red")

        elif cmd == "/history":
            h = docqa.history
            if not h:
                _print("暂无对话历史", "bold yellow")
            else:
                for msg in h:
                    role = "👤 用户" if msg["role"] == "user" else "🤖 助手"
                    _print(f"\n{role}:", "bold blue")
                    content = msg["content"]
                    # 不打印完整的上下文注入内容，截断显示
                    if len(content) > 500:
                        content = content[:500] + "..."
                    _print(content)

        elif cmd.startswith("/"):
            _print(f"未知命令: {cmd}", "bold red")

        else:
            # 纯文本默认作为问题
            _print("思考中...", "bold yellow")
            try:
                answer = docqa.ask(cmd)
                _print("")
                if console:
                    console.print(Markdown(answer))
                else:
                    _print(answer)
                _print("")
            except Exception as e:
                _print(f"请求失败: {e}", "bold red")


def main():
    _run_cli()


if __name__ == "__main__":
    main()
