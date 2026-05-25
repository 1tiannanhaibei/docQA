"""
DocQA 基本用法示例。

使用前请设置环境变量：
    export DEEPSEEK_API_KEY="your-api-key"
"""

from docqa import DocQA
from docqa.config import Config


def main():
    # 自定义配置
    config = Config(
        api_key="your-deepseek-api-key",  # 或通过环境变量设置
        chunk_size=500,
        chunk_overlap=50,
        top_k=5,
        temperature=0.7,
    )

    docqa = DocQA(config)

    # 1. 加载 PDF 文档
    count = docqa.load_pdf("path/to/your/document.pdf")
    print(f"已索引 {count} 个文本块")

    # 2. 检索相关片段
    results = docqa.search("这篇文档的主要内容是什么？")
    for r in results:
        print(f"第{r['page']}页 [相关度: {r['score']}]: {r['text'][:100]}...")

    # 3. 问答
    answer = docqa.ask("请总结文档的核心观点")
    print(answer)

    # 4. 多轮对话（自动携带历史）
    answer = docqa.ask("上一个回答中提到的主要人物是谁？")
    print(answer)

    # 5. 清空对话历史，保留文档索引
    docqa.reset_conversation()

    # 6. 完全重置
    docqa.reset()


if __name__ == "__main__":
    main()
