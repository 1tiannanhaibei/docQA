"""app_v1.py —— 基础文档问答

读取 data/parsed/ 下所有 .txt 文件，拼接为上下文，调用 DeepSeek API 回答问题。
单轮问答，无对话历史。

用法：
    python app_v1.py
"""

import sys
import json
from pathlib import Path
from openai import OpenAI

# ---- 配置 ----
PARED_DIR = Path("data/parsed")


def load_config():
    """加载 API Key（优先环境变量，其次 .env）。"""
    from docqa.config import get_config
    return get_config()


def load_all_chapters(parsed_dir: Path) -> str:
    """遍历 parsed/ 下所有子目录，拼接全部 .txt 内容。"""
    all_text = []
    if not parsed_dir.exists():
        return ""

    for book_dir in sorted(parsed_dir.iterdir()):
        if not book_dir.is_dir():
            continue
        for txt_file in sorted(book_dir.glob("*.txt")):
            text = txt_file.read_text(encoding="utf-8")
            all_text.append(f"--- {book_dir.name}/{txt_file.name} ---\n{text}")

    return "\n\n".join(all_text)


def ask(client: OpenAI, question: str, context: str) -> str:
    """单次问答，不携带历史。"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": "你是一个专业的文档问答助手。请根据提供的文档内容回答问题。如果文档内容不足以回答，请明确告知。",
            },
            {
                "role": "user",
                "content": f"文档内容：\n{context}\n\n问题：{question}",
            },
        ],
        temperature=0.7,
        max_tokens=2048,
    )
    return resp.choices[0].message.content


def main():
    cfg = load_config()
    client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    print("加载文档...")
    context = load_all_chapters(PARED_DIR)
    if not context:
        print("data/parsed/ 下未找到文档。请先运行 pdf_chapter_parser 解析 PDF。")
        sys.exit(1)

    print(f"已加载文档，总长度 {len(context)} 字符\n")

    while True:
        try:
            question = input("请输入问题 (输入 /exit 退出):\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question == "/exit":
            print("再见！")
            break

        print("\n思考中...\n")
        answer = ask(client, question, context)
        print(answer)
        print()


if __name__ == "__main__":
    main()
