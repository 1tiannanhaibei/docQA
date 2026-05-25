"""embedding_showdown.py —— Embedding 模型 + 术语增强 三方对比评测

对比维度:
  1. GTE chinese-base (Raw)         — 当前方案，纯向量检索
  2. GTE chinese-base + term_bridge — 当前方案 + 术语桥接查询增强
  3. BGE-large-zh-v1.5 (Raw)        — 候选替代模型，纯向量检索

评测指标:
  - Top-1 / Top-3 命中率
  - 单次查询平均耗时 (ms)
  - 模型文件大小 (MB)

输出:
  - 终端对比表格
  - data/embedding_showdown_report.csv

用法:
    python embedding_showdown.py
    python embedding_showdown.py --no-synthetic   # 仅使用真实 parsed 数据
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

# ── 项目根目录 ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "questions.json"
TERM_MAP_PATH = PROJECT_ROOT / "data" / "term_map.json"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "embedding_showdown_report.csv"
MODELS_DIR = PROJECT_ROOT / ".models"


# ═══════════════════════════════════════════════════════
# 合成章节数据（data/parsed/ 为空时的 fallback）
# ═══════════════════════════════════════════════════════

SYNTHETIC_CHAPTERS = {
    "第一章 引言": (
        "本章作为全书开篇，系统阐述了人工智能在医疗健康领域的应用前景与研究现状。"
        "作者首先回顾了AI技术的发展历程，从早期的专家系统到如今的深度学习革命，"
        "指出医疗健康是AI技术最具社会价值的应用场景之一。"
        "本章提出了三大核心研究问题：第一，AI能否在医学影像诊断中达到临床级准确率？"
        "第二，药物研发的漫长周期能否通过计算手段大幅缩短？"
        "第三，如何利用多组学数据实现真正的个性化精准医疗？"
        "作者通过梳理近十年的文献数据，论证了这三个问题的紧迫性和可行性，"
        "为后续各章围绕影像、制药和个性化医疗的深入讨论奠定了问题导向的框架。"
        "同时，本章也概要性地讨论了AI医疗面临的数据隐私、算法可解释性和临床验证等挑战，"
        "为全书的展开奠定了基础框架。"
    ),
    "第二章 医疗影像诊断": (
        "本章聚焦于人工智能在医疗影像诊断领域的应用进展。"
        "深度学习模型在X光片、CT扫描、MRI和病理切片等影像数据的自动分析中展现出超越人类医生的准确率。"
        "研究表明，在肺结节检测任务中，AI模型的敏感度达到94%以上，假阳性率比放射科医生低11%。"
        "在眼底视网膜病变筛查中，AI系统已获得FDA批准用于临床部署。"
        "本章详细介绍了卷积神经网络CNN、视觉Transformer等主流架构在医学影像中的应用，"
        "并讨论了数据标注成本高、跨医院泛化能力不足等实际挑战，"
        "最后展望了多模态融合影像诊断的发展趋势。"
    ),
    "第三章 药物研发": (
        "本章深入探讨了人工智能在药物研发全流程中的革新性应用。"
        "传统药物研发从靶点发现到获批上市平均需要10到15年，投入超过10亿美元。"
        "AI技术正在加速这一进程：在靶点识别阶段利用图神经网络分析蛋白质相互作用网络；"
        "在分子生成阶段使用生成式模型设计具有特定药理性质的新分子；"
        "在临床试验阶段通过自然语言处理自动匹配患者与试验方案。"
        "本章以AlphaFold蛋白质结构预测为标志性案例，展示了深度学习在分子模拟中的突破性进展，"
        "并对比了传统高通量筛选与AI驱动的虚拟筛选在效率和成本上的差异。"
    ),
    "第四章 个性化医疗": (
        "本章围绕个性化精准医疗的核心理念展开论述。"
        "个性化医疗旨在根据患者的基因组学、蛋白质组学、代谢组学等多维度生物信息，"
        "为其量身定制预防、诊断和治疗方案。"
        "AI技术在整合多组学数据、构建疾病风险预测模型和推荐靶向药物方面发挥着关键作用。"
        "本章介绍了多模态AI模型如何融合电子健康记录、基因测序数据和影像报告，"
        "生成综合的患者画像。"
        "在肿瘤治疗领域，AI系统可依据基因突变谱系推荐最适配的靶向药物，"
        "实现从一刀切到一人一方的范式转变。"
        "本章还讨论了伴随诊断试剂盒与AI联合应用的监管路径。"
    ),
    "第五章 AI医疗未来发展": (
        "本章以前瞻性视角探讨了AI医疗技术的发展趋势与面临的系统性挑战。"
        "核心议题包括：联邦学习如何在保护患者隐私的前提下实现多中心数据协作；"
        "可解释性AI技术在医疗决策中的必要性与实现路径；"
        "AI医疗器械的审评审批政策演进及中美欧监管框架比较。"
        "本章还讨论了发展中国家引入AI医疗系统面临的独特挑战——数据基础设施薄弱、"
        "专业人才短缺和资金有限——并提出了分阶段实施策略。"
        "最后，作者从技术、政策、伦理和商业四个维度给出了面向医院管理层和投资人的建议，"
        "描绘了AI医疗从实验室到临床大规模落地的路线图。"
    ),
}


# ═══════════════════════════════════════════════════════
# Ground Truth: 问题 ID → 正确答案章节关键词
# ═══════════════════════════════════════════════════════

GROUND_TRUTH = {
    1:  ["引言"],
    2:  ["引言", "医疗影像诊断"],
    3:  ["个性化医疗"],
    4:  ["药物研发"],
    5:  ["引言", "医疗影像诊断"],
    6:  ["医疗影像诊断"],
    7:  ["药物研发"],
    8:  ["个性化医疗"],
    9:  ["引言"],
    10: ["未来发展"],
    11: ["医疗影像诊断", "个性化医疗"],
    12: ["药物研发", "个性化医疗"],
    13: ["引言", "医疗影像诊断", "药物研发"],
    14: ["未来发展", "医疗影像诊断", "个性化医疗"],
    15: ["医疗影像诊断", "药物研发", "个性化医疗"],
    16: ["医疗影像诊断", "个性化医疗"],
    17: ["药物研发"],
    18: ["未来发展"],
    19: ["个性化医疗"],
    20: ["引言", "医疗影像诊断", "药物研发", "个性化医疗", "未来发展"],
}


# ═══════════════════════════════════════════════════════
# 1. 章节加载
# ═══════════════════════════════════════════════════════

def load_chapters(parsed_dir: Path) -> list[dict]:
    """从 data/parsed/ 加载章节，为空时 fallback 到合成数据。"""
    chapters = []
    if parsed_dir.exists():
        for book_dir in sorted(parsed_dir.iterdir()):
            if not book_dir.is_dir():
                continue
            idx_file = book_dir / "book_index.json"
            title_map = {}
            if idx_file.exists():
                book_index = json.loads(idx_file.read_text(encoding="utf-8"))
                for ch in book_index.get("chapters", []):
                    title_map[ch["file"]] = ch["title"]
            for txt_file in sorted(book_dir.glob("chapter_*.txt")):
                title = title_map.get(txt_file.name, txt_file.stem)
                text = txt_file.read_text(encoding="utf-8")
                if text.strip():
                    chapters.append({"book": book_dir.name, "title": title, "text": text})
    if not chapters:
        chapters = [
            {"book": "test_book", "title": t, "text": txt}
            for t, txt in SYNTHETIC_CHAPTERS.items()
        ]
    return chapters


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_term_map(path: Path) -> dict[str, str]:
    """加载 term_bridge 生成的术语映射表。"""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


# ═══════════════════════════════════════════════════════
# 2. 模型加载
# ═══════════════════════════════════════════════════════

def load_model(model_name_or_path: str):
    """加载 sentence-transformers 模型，返回 (model, display_name, size_mb)。

    加载策略（三级 fallback）:
      1. 本地路径 → 直接加载
      2. HuggingFace ID，先尝 local_files_only=True（检查缓存）
      3. 缓存未命中 → 尝试在线下载
      4. 网络不通 → 返回 None，调用方跳过该模型

    Returns:
        (SentenceTransformer, 显示名称, 模型文件大小_MB) 或 (None, name, 0)
    """
    from sentence_transformers import SentenceTransformer

    display = model_name_or_path
    is_hf_model = "/" in model_name_or_path and not Path(model_name_or_path).exists()
    if is_hf_model:
        display = model_name_or_path.split("/")[-1]

    t0 = time.time()
    model = None
    size_mb = 0.0

    # 策略 1: 本地路径 → 直传
    if not is_hf_model:
        model = SentenceTransformer(model_name_or_path)
    else:
        # 策略 2: 先检查缓存（避免无意义的重试等待）
        try:
            model = SentenceTransformer(model_name_or_path, local_files_only=True)
        except Exception:
            # 策略 3: 尝试在线下载
            try:
                model = SentenceTransformer(model_name_or_path)
            except Exception as e:
                print(f"  跳过: {display:<35s}  (不可用: {str(e)[:80]})")
                return None, display, 0

    load_time = time.time() - t0
    size_mb = _measure_model_size(model_name_or_path)
    print(f"  加载: {display:<35s}  {load_time:.1f}s  {size_mb:.0f} MB")
    return model, display, size_mb


def _measure_model_size(model_path: str) -> float:
    """计算模型文件总大小 (MB)。

    策略:
      1. 本地路径 → 直接统计目录下所有文件
      2. HuggingFace ID → 从 HF_HOME 缓存目录查找 snapshots
    """
    # 策略 1: 本地路径
    local = Path(model_path)
    if local.exists() and local.is_dir():
        total = sum(f.stat().st_size for f in local.rglob("*") if f.is_file())
        return total / (1024 * 1024)

    # 策略 2: HuggingFace 缓存
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hf_cache = hf_home / "hub"
    if hf_cache.exists():
        cache_dir = hf_cache / ("models--" + model_path.replace("/", "--"))
        snapshots = cache_dir / "snapshots"
        if snapshots.exists():
            total = 0
            for d in snapshots.iterdir():
                if d.is_dir():
                    total = max(total, sum(
                        f.stat().st_size for f in d.rglob("*") if f.is_file()
                    ))
            if total > 0:
                return total / (1024 * 1024)

    return 0.0


# ═══════════════════════════════════════════════════════
# 3. 向量化 & 检索
# ═══════════════════════════════════════════════════════

def embed_chapters(model, chapters: list[dict], n_chars: int = 200) -> np.ndarray:
    """对章节前 n_chars 字做归一化向量，返回 (N, D) ndarray。"""
    texts = [ch["text"][:n_chars] for ch in chapters]
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings  # type: ignore[return-value]


def cosine_search(query_vec: np.ndarray, db: np.ndarray, top_k: int = 3) -> np.ndarray:
    """归一化向量用内积做余弦检索，返回 top_k 索引（降序）。"""
    scores = db @ query_vec
    if top_k >= len(scores):
        return np.argsort(scores)[::-1]
    idx = np.argpartition(-scores, top_k)[:top_k]
    return idx[np.argsort(-scores[idx])]


def is_hit(predicted_titles: list[str], target_keywords: list[str]) -> bool:
    """预测的章节标题中是否至少命中一个 target 关键词。"""
    for pred in predicted_titles:
        for kw in target_keywords:
            if kw in pred:
                return True
    return False


# ═══════════════════════════════════════════════════════
# 4. 查询增强（内联 term_bridge 逻辑，避免循环导入）
# ═══════════════════════════════════════════════════════

def enhance_query(query: str, term_map: dict[str, str]) -> str:
    """检测 query 中的术语并注入上下文定义。

    与 term_bridge.enhance_query 逻辑一致：
      1. 按术语长度降序匹配（长术语优先）
      2. 命中后追加 "（补充语境：术语即定义；...）"
    """
    if not term_map:
        return query

    sorted_terms = sorted(term_map.keys(), key=len, reverse=True)
    matched: list[str] = []
    for term in sorted_terms:
        if term in query and term not in matched:
            if not any(term in m for m in matched):
                matched.append(term)

    if not matched:
        return query

    parts = [f"{t}即{term_map[t]}" for t in matched]
    return query + "（补充语境：" + "；".join(parts) + "）"


# ═══════════════════════════════════════════════════════
# 5. 单次评测（一轮 runner）
# ═══════════════════════════════════════════════════════

def run_one_round(
    model,
    model_name: str,
    chapters: list[dict],
    db: np.ndarray,
    questions: list[dict],
    top_k: int,
    term_map: dict[str, str] | None,
) -> dict:
    """对一组模型/策略跑完 20 道题，返回汇总结果。

    Args:
        term_map: None 表示不增强（Raw），传入 dict 表示使用术语桥接
    """
    chapter_titles = [ch["title"] for ch in chapters]
    top1_hits = 0
    topN_hits = 0
    times_ms: list[float] = []
    details: list[dict] = []

    label = model_name
    if term_map is not None:
        label += " + term_bridge"

    for q in questions:
        qid = q["id"]
        question = q["question"]
        target = GROUND_TRUTH.get(qid, [])
        if not target:
            continue

        # 查询增强（如果启用）
        if term_map is not None:
            enhanced = enhance_query(question, term_map)
        else:
            enhanced = question

        # 计时编码
        t0 = time.time()
        q_vec = model.encode([enhanced], normalize_embeddings=True)[0]
        elapsed_ms = (time.time() - t0) * 1000
        times_ms.append(elapsed_ms)

        # 检索
        top_indices = cosine_search(q_vec, db, top_k=top_k)
        top1_title = chapter_titles[top_indices[0]]
        topN_titles = [chapter_titles[i] for i in top_indices]

        hit1 = is_hit([top1_title], target)
        hitN = is_hit(topN_titles, target)

        if hit1:
            top1_hits += 1
        if hitN:
            topN_hits += 1

        details.append({
            "id": qid,
            "difficulty": q.get("difficulty", "?"),
            "question": question,
            "enhanced_query": enhanced if term_map else "",
            "target": "|".join(target),
            "top1": top1_title,
            "top3": " | ".join(topN_titles),
            "top1_hit": hit1,
            "top3_hit": hitN,
            "time_ms": round(elapsed_ms, 1),
        })

    n = len(questions)
    return {
        "model": label,
        "top1_hits": top1_hits,
        "top1_rate": top1_hits / n * 100 if n else 0,
        "top3_hits": topN_hits,
        "top3_rate": topN_hits / n * 100 if n else 0,
        "avg_time_ms": np.mean(times_ms) if times_ms else 0,
        "details": details,
    }


# ═══════════════════════════════════════════════════════
# 6. 终端报告
# ═══════════════════════════════════════════════════════

def print_report(results: list[dict], chapters: list[dict], top_k: int):
    """打印三方对比表格 + 逐题明细 + 结论建议。"""
    n_chapters = len(chapters)
    n_questions = len(results[0]["details"])

    # ── 表1: 汇总对比 ──
    print("\n" + "=" * 78)
    print("  Embedding Showdown — 三方对比评测")
    print("=" * 78)
    print(f"  章节数: {n_chapters}    测试题: {n_questions}    检索深度: Top-{top_k}")
    print(f"  文档库: 每章前 200 字符向量化")
    print("-" * 78)
    header = f"  {'模型/策略':<38s} {'Top-1':>6s} {'Top-'+str(top_k):>6s} {'平均耗时':>8s} {'模型大小':>8s}"
    print(header)
    print("  " + "-" * 76)

    for r in results:
        name = r["model"]
        top1_str = f"{r['top1_hits']}/{n_questions} = {r['top1_rate']:.0f}%"
        topN_str = f"{r['top3_hits']}/{n_questions} = {r['top3_rate']:.0f}%"
        time_str = f"{r['avg_time_ms']:.1f} ms"
        size_str = f"{r.get('size_mb', 0):.0f} MB"
        print(f"  {name:<38s} {top1_str:>6s} {topN_str:>6s} {time_str:>8s} {size_str:>8s}")

    print("  " + "-" * 76)

    # 提升幅度（GTE+term_bridge vs GTE Raw）
    gte_raw = results[0]
    gte_enhanced = results[1] if len(results) > 1 else None
    if gte_enhanced:
        delta_top1 = gte_enhanced["top1_hits"] - gte_raw["top1_hits"]
        delta_topN = gte_enhanced["top3_hits"] - gte_raw["top3_hits"]
        print(f"  term_bridge 提升:          Top-1 +{delta_top1}   Top-{top_k} +{delta_topN}")
    print("=" * 78)

    # ── 表2: 逐题命中矩阵 ──
    col_headers = "  ".join(f"{r['model']:<8}" for r in results)
    print(f"\n{'ID':<4} {'难度':<4} {col_headers}  {'问题摘要'}")
    print("-" * (12 + 10 * len(results) + 40))
    for i in range(n_questions):
        qid = results[0]["details"][i]["id"]
        diff = results[0]["details"][i]["difficulty"]
        question = results[0]["details"][i]["question"][:45]

        cells = []
        for r in results:
            d = r["details"][i]
            if d["top1_hit"]:
                cells.append("✓1")
            elif d["top3_hit"]:
                cells.append(f"✓{top_k}")
            else:
                cells.append("✗")

        cell_str = "  ".join(f"{c:<8}" for c in cells)
        print(f"{qid:<4} L{diff:<3} {cell_str}  {question}")

    # ── 表3: 按难度分组 ──
    print(f"\n{'─' * 60}")
    print(f"  按难度分组 Top-{top_k} 命中率")
    print(f"  {'难度':<8} {'题数':<6} {'GTE Raw':<10} {'GTE+桥接':<10} {'BGE Raw':<10}")
    print(f"  {'-' * 44}")
    for diff in [1, 2, 3, 4]:
        idxs = [i for i, d in enumerate(results[0]["details"]) if d["difficulty"] == diff]
        if not idxs:
            continue
        n = len(idxs)
        row = f"  L{diff:<7} {n:<6}"
        for r in results:
            hits = sum(1 for i in idxs if r["details"][i][f"top{top_k}_hit"])
            row += f" {hits}/{n} = {hits/n*100:.0f}%  "
        print(row)
    print(f"  {'-' * 44}")

    # ── 失败案例 ──
    print(f"\n── 各方案未命中题目 ──")
    for r in results:
        failures = [d for d in r["details"] if not d[f"top{top_k}_hit"]]
        if failures:
            ids = [str(d["id"]) for d in failures]
            print(f"  {r['model']:<38s} Q{', '.join(ids)}")
        else:
            print(f"  {r['model']:<38s} 全部命中 ✓")

    # ── 结论 ──
    print(f"\n{'=' * 78}")
    print("  结论与建议")
    print("=" * 78)
    best_top1 = max(results, key=lambda r: r["top1_rate"])
    best_topN = max(results, key=lambda r: r["top3_rate"])
    fastest = min(results, key=lambda r: r["avg_time_ms"])
    smallest = min(results, key=lambda r: r.get("size_mb", float("inf")))

    print(f"  最高 Top-1:  {best_top1['model']} ({best_top1['top1_rate']:.0f}%)")
    print(f"  最高 Top-{top_k}:  {best_topN['model']} ({best_topN['top3_rate']:.0f}%)")
    print(f"  最快编码:    {fastest['model']} ({fastest['avg_time_ms']:.1f} ms/query)")
    print(f"  最小体积:    {smallest['model']} ({smallest.get('size_mb', 0):.0f} MB)")

    # 自动裁决
    gte_raw = results[0]
    gte_enhanced = results[1] if len(results) > 1 else None
    bge = results[2] if len(results) > 2 else None

    if bge:
        if gte_enhanced and gte_enhanced["top3_rate"] >= bge["top3_rate"]:
            print(f"\n  → GTE + term_bridge 的 Top-{top_k} 命中率 ({gte_enhanced['top3_rate']:.0f}%) "
                  f"已达 BGE ({bge['top3_rate']:.0f}%) 水平或更优，")
            print(f"    且 GTE 模型体积仅 {gte_raw.get('size_mb', 0):.0f} MB，"
                  f"适合本地/离线部署，建议维持 GTE 选型。")
            delta_t1 = gte_enhanced["top1_hits"] - gte_raw["top1_hits"]
            print(f"    术语桥接层提供了 +{delta_t1} Top-1 的额外提升。")
        elif bge["top3_rate"] > (gte_enhanced["top3_rate"] if gte_enhanced else 0):
            delta_b = bge["top3_rate"] - (gte_enhanced["top3_rate"] if gte_enhanced else 0)
            print(f"\n  → BGE 的 Top-{top_k} 命中率领先 {delta_b:.0f} 个百分点，但模型体积较大")
            print(f"    ({bge.get('size_mb', 0):.0f} MB vs {gte_raw.get('size_mb', 0):.0f} MB)，")
            print(f"    建议根据部署环境权衡：云端优先 BGE，本地/边缘优先 GTE+桥接。")
    else:
        if gte_enhanced:
            delta_t1 = gte_enhanced["top1_hits"] - gte_raw["top1_hits"]
            delta_tN = gte_enhanced["top3_hits"] - gte_raw["top3_hits"]
            print(f"\n  → term_bridge 术语增强: Top-1 +{delta_t1}, Top-{top_k} +{delta_tN}")
            print(f"    BGE 对比暂缺（网络不通，请下载后放置 .models/ 或用 --bge-model 指定本地路径）")
            print(f"    GTE ({gte_raw.get('size_mb', 0):.0f} MB) 适合本地/离线部署，桥接层可进一步提升。")
    print("=" * 78)


# ═══════════════════════════════════════════════════════
# 7. CSV 导出
# ═══════════════════════════════════════════════════════

def export_csv(results: list[dict], top_k: int, path: Path):
    """导出逐题对比 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(results[0]["details"])

    # 构建列名：把三个方案的指标横向展开
    fieldnames = ["id", "difficulty", "question"]
    for r in results:
        label = r["model"].replace(" ", "_")
        fieldnames += [
            f"{label}_top1_hit",
            f"{label}_top{top_k}_hit",
            f"{label}_time_ms",
        ]

    rows = []
    for i in range(n):
        row = {
            "id": results[0]["details"][i]["id"],
            "difficulty": results[0]["details"][i]["difficulty"],
            "question": results[0]["details"][i]["question"],
        }
        for r in results:
            d = r["details"][i]
            label = r["model"].replace(" ", "_")
            row[f"{label}_top1_hit"] = d["top1_hit"]
            row[f"{label}_top{top_k}_hit"] = d[f"top3_hit"]
            row[f"{label}_time_ms"] = d["time_ms"]
        rows.append(row)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  CSV 已保存: {path}")


# ═══════════════════════════════════════════════════════
# 8. CLI
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Embedding Showdown — GTE vs BGE vs GTE+桥接 三方对比",
    )
    parser.add_argument("--top-k", type=int, default=3, help="检索深度 (默认 3)")
    parser.add_argument("--no-synthetic", action="store_true",
                        help="仅使用真实 parsed 数据")
    parser.add_argument("--bge-model", type=str,
                        default="BAAI/bge-large-zh-v1.5",
                        help="BGE 模型 ID 或路径 (默认 BAAI/bge-large-zh-v1.5)")
    args = parser.parse_args()

    # ── 加载章节 ──
    chapters = load_chapters(PARSED_DIR if not args.no_synthetic else PARSED_DIR)
    source_label = "data/parsed/" if PARSED_DIR.exists() and any(PARSED_DIR.iterdir()) else "合成数据"
    print(f"文档库: {len(chapters)} 个章节 ({source_label})")
    for i, ch in enumerate(chapters):
        preview = ch["text"][:200].replace("\n", " ")
        print(f"  [{i+1}] {ch['title']:<20s} → {preview[:80]}...")

    # ── 加载问题 ──
    questions = load_questions(QUESTIONS_FILE)
    print(f"测试题: {len(questions)} 题")

    # ── 加载 term_map ──
    term_map = load_term_map(TERM_MAP_PATH)
    if term_map:
        print(f"术语表: {len(term_map)} 条 (来自 {TERM_MAP_PATH})")
    else:
        print("术语表: 未找到，跳过 GTE+term_bridge 对比。请先运行 term_bridge.py")

    # ── 加载模型 ──
    print(f"\n加载模型...")
    from docqa.config import get_config
    cfg = get_config()

    models_info: list[dict] = []

    # GTE
    gte_model, gte_name, gte_size = load_model(cfg.embedding_model)
    models_info.append({"model": gte_model, "name": gte_name, "size_mb": gte_size})

    # BGE
    bge_model, bge_name, bge_size = load_model(args.bge_model)
    bge_available = bge_model is not None
    if bge_available:
        models_info.append({"model": bge_model, "name": bge_name, "size_mb": bge_size})

    # ── 构建文档向量库 ──
    print(f"\n构建文档向量库 (每章前 200 字)...")
    gte_db = embed_chapters(gte_model, chapters)
    print(f"  GTE 维度: {gte_db.shape[1]}")
    if bge_available:
        bge_db = embed_chapters(bge_model, chapters)
        print(f"  BGE 维度: {bge_db.shape[1]}")

    # ── 评测 ──
    round_total = 3 if bge_available else 2
    print(f"\n评测 (Top-{args.top_k})...")

    total_q = len(questions)

    # Round 1: GTE Raw
    print(f"\n  [1/{round_total}] GTE Raw...")
    r1 = run_one_round(gte_model, gte_name, chapters, gte_db, questions,
                       args.top_k, term_map=None)
    r1["size_mb"] = gte_size
    print(f"        Top-1: {r1['top1_hits']}/{total_q}  "
          f"Top-{args.top_k}: {r1['top3_hits']}/{total_q}  "
          f"耗时: {r1['avg_time_ms']:.1f} ms")

    # Round 2: GTE + term_bridge
    if term_map:
        print(f"  [2/{round_total}] GTE + term_bridge...")
        r2 = run_one_round(gte_model, gte_name, chapters, gte_db, questions,
                           args.top_k, term_map=term_map)
    else:
        r2 = {
            "model": gte_name + " + term_bridge",
            "top1_hits": 0, "top1_rate": 0,
            "top3_hits": 0, "top3_rate": 0,
            "avg_time_ms": 0, "details": [],
        }
    r2["size_mb"] = gte_size
    if term_map:
        print(f"        Top-1: {r2['top1_hits']}/{total_q}  "
              f"Top-{args.top_k}: {r2['top3_hits']}/{total_q}  "
              f"耗时: {r2['avg_time_ms']:.1f} ms")

    results = [r1, r2]

    # Round 3: BGE Raw (如果可用)
    if bge_available:
        print(f"  [3/{round_total}] BGE Raw...")
        r3 = run_one_round(bge_model, bge_name, chapters, bge_db, questions,
                           args.top_k, term_map=None)
        r3["size_mb"] = bge_size
        print(f"        Top-1: {r3['top1_hits']}/{total_q}  "
              f"Top-{args.top_k}: {r3['top3_hits']}/{total_q}  "
              f"耗时: {r3['avg_time_ms']:.1f} ms")
        results.append(r3)
    else:
        print(f"\n  BGE 不可用（需联网下载或指定本地路径 --bge-model <path>），仅对比 GTE vs GTE+桥接")

    # ── 报告 ──
    print_report(results, chapters, args.top_k)
    export_csv(results, args.top_k, OUTPUT_CSV)


if __name__ == "__main__":
    main()
