/* feelody · 프런트엔드 로직 */
const $ = (sel) => document.querySelector(sel);

const diaryEl = $("#diary");
const countEl = $("#count");
const submitEl = $("#submit");
const resultsEl = $("#results");
const badgeEl = $("#status-badge");
const badgeText = badgeEl.querySelector(".badge-text");

let engineReady = false;

/* ── 글자 수 ─────────────────────────────────── */
const updateCount = () => {
  countEl.textContent = diaryEl.value.length;
};
diaryEl.addEventListener("input", updateCount);

/* ── 예시 칩 ─────────────────────────────────── */
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    diaryEl.value = chip.dataset.sample;
    updateCount();
    diaryEl.focus();
    diaryEl.scrollIntoView({ behavior: "smooth", block: "center" });
  });
});

/* ── 엔진 상태 폴링 ──────────────────────────── */
async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.status === "ready") {
      engineReady = true;
      badgeEl.dataset.state = "ready";
      badgeText.textContent = `${data.song_count.toLocaleString()}곡 준비 완료`;
      return;
    }
    if (data.status === "error") {
      badgeEl.dataset.state = "error";
      badgeText.textContent = "엔진 오류";
      return;
    }
    badgeText.textContent = "감성 엔진 준비 중…";
  } catch {
    badgeText.textContent = "서버 연결 대기…";
  }
  setTimeout(pollStatus, 2000);
}
pollStatus();

/* ── 추천 요청 ───────────────────────────────── */
async function recommend() {
  const diary = diaryEl.value.trim();
  if (!diary) {
    diaryEl.focus();
    flash("일기를 한 줄이라도 적어주세요 ✍️");
    return;
  }

  submitEl.classList.add("is-loading");
  submitEl.disabled = true;
  renderLoading();

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ diary, top_k: 5 }),
    });

    if (res.status === 503) {
      renderNotice("감성 엔진을 준비하는 중이에요. 잠시 후 다시 시도해 주세요. ⏳");
      return;
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      renderNotice(err.detail || "추천 중 문제가 발생했어요. 다시 시도해 주세요.", true);
      return;
    }

    const data = await res.json();
    renderResults(data.results);
  } catch {
    renderNotice("네트워크 오류예요. 연결을 확인하고 다시 시도해 주세요.", true);
  } finally {
    submitEl.classList.remove("is-loading");
    submitEl.disabled = false;
  }
}

submitEl.addEventListener("click", recommend);
diaryEl.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") recommend();
});

/* ── 렌더링 ─────────────────────────────────── */
function renderLoading() {
  resultsEl.innerHTML = `
    <div class="notice"><strong>당신의 마음을 음악으로 옮기는 중…</strong><br/>가사 속에서 가장 닮은 감정을 찾고 있어요 🎧</div>`;
}

function renderNotice(msg, isError = false) {
  resultsEl.innerHTML = `<div class="notice ${isError ? "error" : ""}">${msg}</div>`;
}

function renderResults(results) {
  if (!results || results.length === 0) {
    renderNotice("닮은 노래를 찾지 못했어요. 조금 더 자세히 적어볼까요?");
    return;
  }

  const head = `
    <div class="results-head">
      <h2>오늘의 마음과 닮은 노래</h2>
      <p>가사의 감정이 당신의 일기와 가까운 순서예요</p>
    </div>`;

  const cards = results
    .map((r, i) => {
      const pct = Math.round(r.score * 100);
      const q = encodeURIComponent(`${r.singer} ${r.song_name}`);
      return `
      <article class="song" style="animation-delay:${i * 80}ms">
        <div class="rank">${r.rank}</div>
        <div class="song-main">
          <div class="song-title">${esc(r.song_name)}</div>
          <div class="song-meta">${esc(r.singer)} · ${r.year}</div>
          <p class="song-lyrics">${esc(r.lyrics_preview)}</p>
        </div>
        <div class="song-actions">
          <div class="match" style="--p:${pct}%">
            <div><span>${pct}</span><small>일치</small></div>
          </div>
          <a class="listen" href="https://www.youtube.com/results?search_query=${q}" target="_blank" rel="noopener">▶ 듣기</a>
        </div>
      </article>`;
    })
    .join("");

  resultsEl.innerHTML = head + cards;
  resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

function flash(msg) {
  badgeText.textContent = msg;
  const prev = badgeEl.dataset.state;
  setTimeout(() => {
    if (engineReady) badgeText.textContent = badgeText.textContent;
    badgeEl.dataset.state = prev;
  }, 1800);
}

function esc(s) {
  const d = document.createElement("div");
  d.textContent = s ?? "";
  return d.innerHTML;
}
