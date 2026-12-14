"""README 그래프(assets/pilot_pick_*.png)를 공개 점수표에서 다시 그린다. matplotlib과 맑은 고딕(또는 나눔고딕)이 필요하다."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify import HERE, ci, mean, rankings, read

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False
truth = {(r["diary_id"], r["lyric_group_id"]): int(r["score"]) for r in read("eval/scores.csv")}
spec = json.loads((HERE / "eval/pilot_llm/spec.json").read_text(encoding="utf-8"))
pred = {}
for r in read("eval/pilot_llm/scores.csv"):
    pred.setdefault(r["tag"], {}).setdefault(r["diary_id"], []).append((int(r["score"]), truth[r["diary_id"], r["lyric_group_id"]] >= 2))
rows = []
for tag, name in [("gemma4-12b-nothink", "Gemma 4 12B"), ("gemma4-12b-think", "Gemma 4 12B, 생각 켬"),
                  ("qwen3.5-9b-think", "Qwen3.5 9B, 생각 켬"), ("qwen3-8b", "Qwen3 8B"), ("ax4.0-light", "A.X 4.0 Light")]:
    assert len(pred[tag]) == len(spec)
    rows.append((name, [mean(ok for s, ok in v if s == max(s for s, _ in v)) for v in pred[tag].values()]))
for path, name in [("runs/exp02/kure_mean_csls.jsonl", "검색 1위: KURE + 허브 보정"), ("runs/exp02/e5_mean.jsonl", "검색 1위: E5")]:
    run = rankings(HERE / path)
    rows.append((name, [float(truth[d, run[d][0]] >= 2) for d in spec]))
rows.sort(key=lambda r: mean(r[1]))
rand = mean(mean(truth[d, g] >= 2 for _, g in v) for d, v in spec.items())
best = mean(max(truth[d, g] for _, g in v) >= 2 for d, v in spec.items())

THEMES = {"light": ("#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#8c8c8c"),
          "dark": ("#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#338ced", "#8c8c8c")}
for mode, (bg, ink, sub, grid, base, accent, gray) in THEMES.items():
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=180, facecolor=bg)
    ax.set_facecolor(bg)
    for y, (name, x) in enumerate(rows):
        c = accent if name == "Gemma 4 12B" else gray
        lo, hi = ci(x)
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(mean(x), y, "o", ms=10, color=c, mec=bg, mew=2, zorder=3)
        ax.text(1.02, y, f"{mean(x):.2f}", color=ink, va="center", fontsize=11, weight="bold" if c == accent else "normal")
    for v, t in [(rand, f"무작위로 고름 {rand:.2f}"), (best, f"가장 좋은 곡 {best:.2f}")]:
        ax.axvline(v, color=base, lw=1.2, zorder=1)
        ax.text(v, len(rows) - .35, t, color=sub, ha="center", va="bottom", fontsize=9.5)
    ax.set(xlim=(0, 1), ylim=(-.6, len(rows) - .4), yticks=range(len(rows)), xticks=[0, .2, .4, .6, .8, 1])
    ax.set_yticklabels([r[0] for r in rows], color=ink, fontsize=11)
    ax.tick_params(axis="x", colors=sub, labelsize=9.5, length=0); ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=grid, lw=.8, zorder=0); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("고른 한 곡이 적합한 비율 (점: 평균, 선: 95% 구간, dev 일기 40편)", color=sub, fontsize=9.5, labelpad=8)
    (HERE / "assets").mkdir(exist_ok=True)
    fig.savefig(HERE / f"assets/pilot_pick_{mode}.png", facecolor=bg, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)
