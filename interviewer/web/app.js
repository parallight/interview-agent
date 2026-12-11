// 极简前端：文字 + 语音。语音回答 = MediaRecorder 录音 → /api/asr；朗读 = /api/tts 逐句返回、逐句播放。
const $ = (id) => document.getElementById(id);
const shareId = (location.pathname.match(/^\/s\/([\w-]+)/) || [])[1] || null;
let session = null;

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res;
}

function add(who, text, trace) {
  const div = document.createElement("div");
  div.className = "msg " + (who === "me" ? "me" : "bot");
  const b = document.createElement("span");
  b.className = "bubble";
  b.textContent = text;
  div.appendChild(b);
  if (trace && $("showTrace").checked) {
    const t = document.createElement("div");
    t.className = "trace";
    t.textContent = trace.map((s) => s.type === "tool" ? `[${s.step}] ${s.ok ? "✓" : "✗"} ${s.tool}(${s.args})` : `[${s.step}] ${s.type}`).join("\n");
    div.appendChild(t);
  }
  $("log").appendChild(div);
  $("log").scrollTop = $("log").scrollHeight;
}

async function init() {
  const cfg = await (await api("/api/config")).json();
  $("badge").textContent = `模型：${cfg.model}${cfg.mock ? "（mock）" : ""}`;
  for (const [k, v] of Object.entries(cfg.roles)) $("role").add(new Option(v, k));
  if (shareId) {
    const s = await (await api(`/api/shares/${shareId}`)).json();
    $("title").textContent = s.interviewer_name;
    $("role").value = s.role;
    $("role").disabled = true;
  }
}

async function send(text) {
  add("me", text);
  $("input").value = "";
  const r = await (await api(`/api/sessions/${session}/chat`, { method: "POST", body: JSON.stringify({ message: text }) })).json();
  add("bot", r.reply, r.trace);
  if ($("speak").checked && r.current_question_kind !== "code") speak().catch(console.warn);
  return r;
}

// ---------- 朗读：按句流式 ----------
let queue = Promise.resolve();
async function speak() {
  const res = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: session }) });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 1);
      if (!line.trim()) continue;
      const item = JSON.parse(line);
      if (item.error) { console.warn(item.error); return; }
      const audio = new Audio("data:audio/wav;base64," + item.audio_b64);
      queue = queue.then(() => new Promise((ok) => { audio.onended = ok; audio.onerror = ok; audio.play().catch(ok); }));
    }
  }
}

// ---------- 语音回答 ----------
let rec = null, chunks = [];
async function toggleMic() {
  if (rec) { rec.stop(); return; }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  rec = new MediaRecorder(stream);
  chunks = [];
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    $("mic").classList.remove("rec"); $("mic").textContent = "🎙 语音回答";
    rec = null;
    const fd = new FormData();
    fd.append("audio", new Blob(chunks, { type: "audio/webm" }), "answer.webm");
    const r = await fetch("/api/asr", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) { alert(data.detail); return; }
    await send(data.text);
  };
  rec.start();
  $("mic").classList.add("rec"); $("mic").textContent = "⏹ 结束录音";
}

$("start").onclick = async () => {
  $("start").disabled = true;
  const s = await (await api("/api/sessions", { method: "POST", body: JSON.stringify({ role: $("role").value, share_id: shareId }) })).json();
  session = s.session_id;
  await api(`/api/sessions/${session}/resume`, { method: "POST", body: JSON.stringify({ text: $("resume").value }) });
  $("setup").hidden = true; $("chat").hidden = false;
  await send("你好，我准备好了，开始面试吧。");
};
$("form").onsubmit = (e) => { e.preventDefault(); const t = $("input").value.trim(); if (t) send(t).catch((err) => alert(err.message)); };
$("input").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("form").requestSubmit(); };
$("mic").onclick = () => toggleMic().catch((e) => alert("无法录音：" + e.message));
$("end").onclick = async () => {
  await send("结束面试");
  const p = await (await api(`/api/sessions/${session}/profile`)).json();
  $("profile").hidden = false;
  $("profile").textContent = JSON.stringify(p, null, 2);
};
$("share").onclick = async () => {
  const name = prompt("给你的面试官起个名字", "我的 AI 面试官") || "我的 AI 面试官";
  const r = await (await api("/api/shares", { method: "POST", body: JSON.stringify({ session_id: session, interviewer_name: name }) })).json();
  prompt("把这个链接发给同桌（每个人的面试记录互相看不到）：", r.url);
};
$("forget").onclick = async () => {
  if (!confirm("删除这场面试的简历、对话和能力分析？")) return;
  await api(`/api/sessions/${session}`, { method: "DELETE" });
  location.reload();
};
init().catch((e) => add("bot", "初始化失败：" + e.message));
