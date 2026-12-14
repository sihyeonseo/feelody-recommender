"""곡 가사와 일기를 같은 형식의 '감정 카드'로 요약한다 (Gemma 4 12B, llama-server).

곡 카드는 곡마다 한 번만 만들면 된다. 일기도 같은 형식으로 요약해 두면 카드끼리 비교하는 검색(B+)을 해 볼 수 있다.
가상 일기는 만들지 않는다. 입력에 실제로 있는 감정만 요약한다.
"""
import json, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import llama_runner as R

PROMPT = """아래 {kind} 읽고 그 안에 담긴 감정을 요약하라. 영어가 섞여 있으면 뜻을 읽어라.

- emotions: 핵심 감정 2~4개 (한국어 명사, 예: 그리움, 자책, 설렘, 해방감)
- arc: 감정의 흐름이나 결말 방향 한 문장 (예: "미련으로 시작해 놓아주기로 마음먹는다")
- valence: 전체 정서 -2(매우 어두움) ~ 2(매우 밝음) 정수
- energy: 0(잔잔) ~ 2(격렬) 정수
- summary: 어떤 마음인지 2문장으로 요약. 고유명사와 소재(장소, 음식, 계절 등)는 빼고 감정과 그 이유 중심으로 쓴다.

글에 실제로 드러난 감정만 쓰고, 없는 사연을 지어내지 마라.
반드시 JSON 객체 하나만 출력한다: {{"emotions": ["..."], "arc": "...", "valence": 0, "energy": 0, "summary": "..."}}

[{label}]
{text}"""
KIND = {"song": ("노래 가사를", "가사"), "diary": ("일기를", "일기")}


def parse_card(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        c = json.loads(m[0]) if m else None
        ok = c and c["emotions"] and all(isinstance(e, str) for e in c["emotions"]) and c["summary"].strip() \
            and c["arc"].strip() and int(c["valence"]) in range(-2, 3) and int(c["energy"]) in range(3)
        return {"emotions": c["emotions"], "arc": c["arc"], "valence": int(c["valence"]), "energy": int(c["energy"]),
                "summary": c["summary"]} if ok else None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
        return None


def make(kind, items, out, tag, slots, kwargs, max_chars=6000):
    """items: [(id, 원문)]. 형식이 틀리면 두 번까지 다시 묻고, 그래도 안 되면 건너뛴다(다시 실행하면 재시도)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [x for x in items if x[0] not in done]
    print(f"{kind}: 전체 {len(items)}, 완료 {len(done)}, 이번 {len(todo)}", flush=True)
    ko, label = KIND[kind]

    def one(x):
        for k in range(3):
            text, _, _, u, dt = R.ask(PROMPT.format(kind=ko, label=label, text=x[1].strip()[:max_chars]),
                                      kwargs, 500, 0.2 + 0.2 * k, k)
            c = parse_card(text)
            if c:
                return {"id": x[0], **c, "model": tag, "latency_s": round(dt, 2), "output_tokens": u.get("completion_tokens")}

    t0, bad = time.time(), 0
    with ThreadPoolExecutor(slots) as ex, out.open("a", encoding="utf-8") as f:
        for i, fu in enumerate(as_completed([ex.submit(one, x) for x in todo]), 1):
            r = fu.result()
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            else:
                bad += 1
            if i in (1, 10) or i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}, 실패 {bad}, 남은 시간 약 {(time.time() - t0) / i * (len(todo) - i) / 60:.0f}분", flush=True)
