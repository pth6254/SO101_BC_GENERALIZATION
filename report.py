"""결과를 마크다운 관찰표로 만드는 헬퍼."""
import math

SCEN_LABEL = {
    "train_start": "학습 시작점→고정 목표",
    "unseen_start": "미학습 시작점→고정 목표",
    "wide_start": "무작위 시작점 100개→고정 목표",
    "wide_start_goal": "무작위 시작점→무작위 목표 100개",
    "wide_start_goal_push": "무작위 시작·목표 + 60스텝째 외란",
}


def f(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


def pct(x):
    return f"{x * 100:.0f}%"


def scenario_table(rec_list, names=("train_start", "unseen_start", "wide_start", "wide_start_goal")):
    """실험별 x 시나리오별 상세 관찰표."""
    lines = ["| 실험 | 시나리오 | 성공률 | 최종오차 평균 [rad] | 도달 스텝 | 전문가 궤적 오차 [rad] | 부드러움 Δ²a | 최대 튐 Δa |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rec_list:
        for k in names:
            if k not in r["eval"]:
                continue
            e = r["eval"][k]
            lines.append(f"| {r['name']} | {SCEN_LABEL[k]} | {pct(e['success_rate'])} | {f(e['final_err_mean'], 3)} | "
                         f"{f(e['reach_step'], 0)} | {f(e.get('track_err'), 3)} | {f(e['smooth_d2'], 5)} | {f(e['jump_max'], 3)} |")
    return "\n".join(lines)


def summary_table(rec_list, cols=("wide_start", "wide_start_goal"), extra=None):
    """실험별 한 줄 요약: Test MSE, 학습 시간, 주요 시나리오 성공률."""
    extra = extra or []
    head = ["실험"] + [h for h, _ in extra] + ["Test MSE", "학습 시간 [s]"] + \
           [f"성공률: {SCEN_LABEL[c]}" for c in cols] + ["부드러움 Δ²a"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rec_list:
        row = [r["name"]] + [str(fn(r)) for _, fn in extra] + [f"{r['test_mse']:.2e}", f"{r['train_time']:.1f}"]
        row += [pct(r["eval"][c]["success_rate"]) for c in cols]
        row += [f(r["eval"][cols[-1]]["smooth_d2"], 5)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def pm(d, scale=1.0, nd=0, unit=""):
    if d["mean"] != d["mean"]:
        return "-"
    return f"{d['mean'] * scale:.{nd}f}±{d['std'] * scale:.{nd}f}{unit}"


def agg_table(aggs, cols=("wide_start", "wide_start_goal"), extra=None, mark_best=None):
    """시드 평균±표준편차 요약표. mark_best: 굵게 표시할 실험 이름."""
    extra = extra or []
    head = ["실험"] + [h for h, _ in extra] + ["Test MSE", "학습 시간 [s]"] + \
           [f"성공률: {SCEN_LABEL[c]}" for c in cols] + [f"최종오차 중앙값 [rad] ({SCEN_LABEL[cols[-1]]})", "부드러움 Δ²a (x1e-4)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for a in aggs:
        nm = f"**{a['name']} ★**" if a["name"] == mark_best else a["name"]
        row = [nm] + [str(fn(a)) for _, fn in extra]
        row += [f"{a['test_mse']['mean']:.2e}", pm(a["train_time"], nd=1)]
        row += [pm(a["eval"][c]["success_rate"], 100, 0, "%") for c in cols]
        row += [pm(a["eval"][cols[-1]]["final_err_median"], 1, 3), pm(a["eval"][cols[-1]]["smooth_d2"], 1e4, 2)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
