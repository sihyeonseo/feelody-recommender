"""Colab(T4)이나 AWS GPU 서버에서 llama.cpp llama-server로 GGUF 모델을 띄워 예비 채점을 시킨다.

judge_pilot.build_prompts()와 같은 프롬프트(일기 1편 + 그 일기의 곡들)를 쓰므로
기존 결과(out_*.jsonl)와 judge_pilot.py score로 바로 비교할 수 있다.
생각 과정은 일기를 인용할 수 있어 저장하지 않고 길이만 남긴다.
"""
import json, os, socket, subprocess, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PORT = None  # start()에서 빈 포트를 고른다 (Colab은 8080을 이미 쓰고 있다)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_server(root):
    """압축을 푼 폴더에서 llama-server와 .so 폴더들을 찾는다."""
    exe = next(p for p in Path(root).rglob("llama-server") if p.is_file())
    libs = sorted({str(p.parent) for p in Path(root).rglob("*.so*")})
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))
    return str(exe), env


def start(root, gguf, slots, ctx, budget, log="/content/server.log"):
    global PORT
    PORT = free_port()
    exe, env = find_server(root)
    cmd = [exe, "-m", gguf, "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "all", "-c", str(ctx * slots),
           "-np", str(slots), "--reasoning-format", "deepseek", "--reasoning-budget", str(budget),
           "--reasoning-budget-message", "\n이제 생각을 마치고 지정된 형식으로 답한다.\n"]
    proc = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("서버가 꺼졌습니다:\n" + "".join(open(log, errors="replace").readlines()[-25:]))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError("10분 안에 서버가 준비되지 않았습니다")


def ask(prompt, kwargs, max_tokens, temperature=0.6, seed=0):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature,
            "top_p": 0.95, "seed": seed, "chat_template_kwargs": kwargs}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for k in range(4):  # 잠깐 연결이 끊기는 정도는 다시 시도한다
        t = time.time()
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                j = json.load(r)
            break
        except (urllib.error.URLError, OSError):
            if k == 3:
                raise
            time.sleep(5 * (k + 1))
    c = j["choices"][0]
    text, think = c["message"].get("content") or "", c["message"].get("reasoning_content") or ""
    if not text.strip():  # 생각을 끝냈다는 표시 없이 답까지 쓴 경우(Kanana-2): 생각 속의 JSON 줄만 건진다
        text = "\n".join(l.strip() for l in think.splitlines() if l.strip().startswith("{"))
    return text, len(think), c.get("finish_reason"), j.get("usage", {}), time.time() - t


def run(prompts, n_items, out, tag, kwargs, budget, slots, limit=None, parse=None):
    """끝난 일기는 건너뛴다. parse를 주면 빠진 줄 수를 바로 보여 준다."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["diary_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [p for p in prompts if p["diary_id"] not in done][:limit]
    print(f"{tag}: 이미 끝난 일기 {len(done)}편, 이번에 할 일기 {len(todo)}편", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(slots) as ex:
        futs = {ex.submit(ask, p["prompt"], kwargs, budget + 200 * n_items[p["diary_id"]] + 300): p["diary_id"]
                for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            text, think, fin, usage, dt = f.result()
            with out.open("a", encoding="utf-8") as fo:
                fo.write(json.dumps({"diary_id": d, "model": tag, "text": text, "latency_s": round(dt, 2),
                                     "slots": slots, "think_chars": think, "finish": fin,
                                     "usage": {"prompt_tokens": usage.get("prompt_tokens"),
                                               "output_tokens": usage.get("completion_tokens")}},
                                    ensure_ascii=False) + "\n")
            got = f", 채점 {len(parse(text))}/{n_items[d]}곡" if parse else ""
            left = (time.time() - t0) / i * (len(todo) - i) / 60
            print(f"  {i}/{len(todo)}  {dt:.0f}초, 생각 {think}자{got}, 종료={fin}, 남은 시간 약 {left:.0f}분", flush=True)
