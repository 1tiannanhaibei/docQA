from openai import OpenAI
from .config import get_config

SYSTEM_PROMPT = """你是一个专业的文档问答助手。请根据提供的文档片段回答用户的问题。

规则：
1. 优先依据文档片段的内容回答，引用时注明来源页码
2. 如果文档片段不足以回答问题，请明确告知用户
3. 回答简洁准确，使用中文
4. 如果用户的问题与文档无关，也可以基于你的知识回答，但要说明超出文档范围"""


class Conversation:
    """多轮对话管理器，维护历史并在上下文窗口中注入检索结果。"""

    def __init__(self):
        self._cfg = get_config()
        self._client = OpenAI(api_key=self._cfg.api_key, base_url=self._cfg.base_url)
        self._messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, question: str, context_chunks: list[dict] | None = None) -> str:
        """基于检索上下文回答用户问题。

        Args:
            question: 用户问题
            context_chunks: 检索到的相关文本块
        """
        # 构建带上下文的用户消息
        user_content = self._build_user_message(question, context_chunks)
        self._messages.append({"role": "user", "content": user_content})

        self._trim_history()

        resp = self._client.chat.completions.create(
            model=self._cfg.llm_model,
            messages=self._messages,
            temperature=self._cfg.temperature,
            max_tokens=self._cfg.max_tokens,
        )

        answer = resp.choices[0].message.content
        self._messages.append({"role": "assistant", "content": answer})
        return answer

    def reset(self):
        """清空对话历史，保留系统提示词。"""
        self._messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    @property
    def history(self) -> list[dict]:
        """返回当前消息历史（不含 system prompt）。"""
        return self._messages[1:]

    def _build_user_message(
        self, question: str, context_chunks: list[dict] | None
    ) -> str:
        if not context_chunks:
            return question

        parts = []
        for i, chunk in enumerate(context_chunks, 1):
            parts.append(
                f"[片段{i} | 第{chunk.get('page', '?')}页]\n{chunk['text']}"
            )

        context_str = "\n\n".join(parts)
        return (
            f"文档参考内容：\n{context_str}\n\n"
            f"用户问题：{question}"
        )

    def _trim_history(self):
        """简单截断：保留 system prompt + 最近 N 条消息。"""
        max_msgs = 20
        if len(self._messages) > max_msgs:
            self._messages = [self._messages[0]] + self._messages[-(max_msgs - 1):]
