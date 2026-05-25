import os
from dataclasses import dataclass, field
from pathlib import Path

# 自动加载项目根目录 .env 文件
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_path)
    except ImportError:
        pass


@dataclass
class Config:
    """DocQA 全局配置，支持环境变量和代码覆写。"""

    # DeepSeek API
    api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    llm_model: str = "deepseek-chat"
    embedding_model: str = "./.models/iic/nlp_gte_sentence-embedding_chinese-base"

    # 文本分割
    chunk_size: int = 500
    chunk_overlap: int = 50

    # 检索
    top_k: int = 5

    # 对话
    max_history_tokens: int = 4000
    temperature: float = 0.7
    max_tokens: int = 2048


_default_config: Config | None = None


def get_config() -> Config:
    global _default_config
    if _default_config is None:
        _default_config = Config()
    return _default_config


def set_config(config: Config) -> None:
    global _default_config
    _default_config = config
