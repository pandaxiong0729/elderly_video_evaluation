"""
重新评测工具 - 支持不同的评测指标组合
使用硬编码的不同配置快速切换评测策略
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict
from config import CSV_ENCODING, DEFAULT_PROFILE, METRIC_PROFILES, RESULTS_CSV
from metrics.bleu_metrics import BLEU1, BLEUN, CER


RESULTS_DIR = Path(RESULTS_CSV).parent


def _profile_metrics(profile):
    metrics = [BLEU1()] if profile["use_bleu1"] else []
    metrics.extend(BLEUN(n) for n in (2, 3, 4) if profile[f"use_bleu{n}"])
    if profile["use_cer"]:
        metrics.append(CER())
    return metrics


def _text_column(columns, names, fragment):
    """优先使用导出表头，旧版英文表头只在匹配唯一时使用。"""
    normalized = {col.strip().lower(): col for col in columns}
    for name in names:
        if name in normalized:
            return normalized[name]
    matches = [col for col in columns if fragment in col.lower()]
    return matches[0] if len(matches) == 1 else None


def get_metric_names(metrics: List) -> List[str]:
    """提取指标名称"""
    return [m.name for m in metrics]


def re_evaluate_with_profile(csv_path: str, profile_key: str = DEFAULT_PROFILE,
                             output_dir: str = None) -> Dict:
    """
    使用预定义的指标组合重新评测
    
    Args:
        csv_path: 原始 CSV 结果文件
        profile_key: 指标组合的 key（bleu1_only, bleu_family, bleu_cer, comprehensive）
        output_dir: 输出目录
        
    Returns:
        Dict: 重新评测的结果
    """
    
    if profile_key not in METRIC_PROFILES:
        print(f"❌ 未知的指标组合: {profile_key}")
        print(f"可用的组合: {list(METRIC_PROFILES.keys())}")
        return None
    
    profile = METRIC_PROFILES[profile_key]
    metrics = _profile_metrics(profile)
    output_dir = output_dir or RESULTS_DIR
    
    print("\n" + "="*80)
    print(f"🔄 重新评测 - {profile_key}")
    print("="*80)
    print(f"描述: {profile['description']}")
    print(f"指标: {', '.join(get_metric_names(metrics))}")
    print()
    
    # 读取 CSV
    csv_file = Path(csv_path)
    if not csv_file.exists():
        print(f"❌ 文件不存在: {csv_path}")
        return None
    
    try:
        # 空预测、前导零和字面量 NA 都是原始文本，不能由类型推断改写。
        df = pd.read_csv(csv_file, dtype=str, keep_default_na=False, encoding=CSV_ENCODING)
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return None
    
    print(f"📋 加载数据: {len(df)} 个样本\n")
    
    # 查找预测文本和参考文本列
    pred_col = _text_column(df.columns, ("预测文本", "predicted_text", "prediction", "predicted", "pred"), "pred")
    ref_col = _text_column(df.columns, ("参考文本", "reference_text", "reference", "ref"), "ref")

    if not pred_col or not ref_col or pred_col == ref_col:
        print(f"❌ 找不到预测文本列或参考文本列")
        print(f"列名: {list(df.columns)}")
        return None
    
    print(f"✓ 找到文本列:")
    print(f"  - 预测: {pred_col}")
    print(f"  - 参考: {ref_col}\n")
    
    # 使用每个指标重新计算
    results = {
        "num_samples": len(df),
        "metrics": {}
    }
    
    print("-"*80)
    print("计算指标...\n")
    
    for metric in metrics:
        print(f"  计算 {metric.name}...", end=" ", flush=True)
        
        scores = metric.compute_batch(df[pred_col], df[ref_col])
        # 与 SimpleEvaluator 一致，保留失败或低分样本。
        avg_score = sum(scores) / len(scores) if scores else 0.0
        
        results["metrics"][metric.name] = {
            "scores": scores,
            "average": avg_score,
            "max": max(scores) if scores else 0.0,
            "min": min(scores) if scores else 0.0,
        }
        
        print(f"✓ 平均: {avg_score:.4f}")
    
    print()
    print("-"*80)
    print("📊 评测结果\n")
    
    for metric_name, metric_result in results["metrics"].items():
        print(f"{metric_name}:")
        print(f"  平均分: {metric_result['average']:.4f}")
        print(f"  最高分: {metric_result['max']:.4f}")
        print(f"  最低分: {metric_result['min']:.4f}")
    
    # 保存新的 CSV（包含原始数据和新的指标列）
    output_df = df.copy()
    for metric_name, metric_result in results["metrics"].items():
        output_df[metric_name] = metric_result["scores"]
    
    output_file = Path(output_dir) / f"re_evaluated_{profile_key}.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_file, index=False, encoding=CSV_ENCODING)
    
    print(f"\n✅ 结果已保存: {output_file}")
    print("="*80 + "\n")
    
    return results


def main():
    """主函数 - 演示用法"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="重新评测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 使用 BLEU-1 评测
  python re_evaluate.py --profile bleu1_only
  
  # 使用 BLEU 家族评测
  python re_evaluate.py --profile bleu_family
  
  # 综合评测
  python re_evaluate.py --profile comprehensive
  
可用的指标组合：
""" + "\n".join([f"  - {k}: {v['description']}" for k, v in METRIC_PROFILES.items()])
    )
    
    parser.add_argument("--csv", type=str, default=RESULTS_CSV,
                       help="输入 CSV 文件路径")
    parser.add_argument("--profile", type=str, default=DEFAULT_PROFILE, choices=METRIC_PROFILES,
                       help="指标组合 (bleu1_only, bleu_family, bleu_cer, comprehensive)")
    parser.add_argument("--output_dir", type=str, default=RESULTS_DIR,
                       help="输出目录")
    
    args = parser.parse_args()
    
    result = re_evaluate_with_profile(
        csv_path=args.csv,
        profile_key=args.profile,
        output_dir=args.output_dir
    )
    if result is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
