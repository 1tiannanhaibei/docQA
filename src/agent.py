"""src/agent.py —— 问答 Agent

负责基于检索到的上下文生成回答并二次验证。
对应原 app_v3.py 中的 Step 3-4。
"""

from openai import OpenAI


class QAAgent:
    """带来源标注和二次验证的问答 Agent。"""

    def __init__(self, client: OpenAI | None = None):
        if client is None:
            from docqa.config import get_config
            cfg = get_config()
            client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
        self._client = client

    def ask(self, question: str, context: str) -> str:
        """完整问答：生成 + 验证。"""
        draft = self._generate_with_citations(context, question)
        return self._verify_answer(draft, context, question)

    def _generate_with_citations(self, context: str, question: str) -> str:
        """Step 3: 基于上下文回答问题，强制标注来源。"""
        prompt = (
            "你是一个严谨的教材问答助手。请严格基于以下章节原文回答用户问题。\n\n"
            "规则:\n"
            "1. 每个观点都必须能在原文中找到依据\n"
            "2. 回答末尾必须标注来源，格式: [来源：第X章 第Y段]\n"
            "3. 如果原文不足以回答某个方面，请明确说明\n"
            "4. 不要使用外部知识，只使用提供的章节内容\n\n"
            f"章节内容:\n{context}\n\n"
            f"用户问题: {question}"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=2048,
        )
        return resp.choices[0].message.content

    def _verify_answer(
        self, draft_answer: str, context: str, question: str
    ) -> str:
        """Step 4: 二次验证 —— 确保回答严格基于原文。"""
        prompt = (
            "你是一位严格的学术审稿人。请检查以下回答是否严格基于原文内容。\n\n"
            f"用户问题: {question}\n\n"
            f"原文内容:\n{context}\n\n"
            f"待审回答:\n{draft_answer}\n\n"
            "检查要点:\n"
            "1. 回答中的每个观点是否可在原文中找到确切依据？\n"
            "2. 是否有引用超出原文范围的任何外部知识？\n"
            "3. 来源标注是否正确？\n\n"
            "请修正以下问题:\n"
            "- 删除或重写任何超出原文范围的内容\n"
            "- 修正错误的来源标注\n"
            "- 补充遗漏的来源标注\n\n"
            "输出修正后的最终回答。如果原回答完全正确，直接输出原回答。"
        )

        resp = self._client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2048,
        )
        return resp.choices[0].message.content
