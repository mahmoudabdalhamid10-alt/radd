/* Radd (ردّ) — Egyptian-Arabic reply desk that runs entirely in the browser.
   No network calls, no API keys, no analytics. The model ships as model.json. */

const state = {
  model: null,
  lang: "ar",
  templateIndex: 0,
  lastIntent: null,
  lastConfidence: 0,
  lastProbabilities: [],
  lastContributions: [],
};

/* ------------------------------------------------------------------ text pipeline
   Must match train.py exactly: same normalisation, same n-grams, same idf. */
const TATWEEL = /\u0640/g;
const DIACRITICS = /[\u064B-\u0652\u0670\u0653-\u0655\u06D6-\u06ED]/g;

function norm(text) {
  let t = text.normalize("NFKC");
  t = t.replace(TATWEEL, "").replace(DIACRITICS, "");
  t = t.replace(/[أإآٱ]/g, "ا").replace(/ى/g, "ي").replace(/ة/g, "ه")
       .replace(/ؤ/g, "و").replace(/ئ/g, "ي");
  t = t.replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660));
  t = t.toLowerCase();
  t = t.replace(/[^0-9a-z\u0621-\u064a]+/g, " ");
  return t.replace(/\s+/g, " ").trim();
}

function features(text) {
  const words = norm(text).split(" ").filter(Boolean);
  const feats = [];
  for (const w of words) feats.push("w:" + w);
  for (let i = 0; i + 1 < words.length; i++) feats.push("b:" + words[i] + "_" + words[i + 1]);
  for (const w of words) {
    const padded = "#" + w + "#";
    for (let i = 0; i + 3 <= padded.length; i++) feats.push("c:" + padded.slice(i, i + 3));
  }
  return feats;
}

function vectorize(text, model) {
  const index = model._index || (model._index = new Map(model.vocab.map((f, i) => [f, i])));
  const counts = new Map();
  for (const f of features(text)) {
    const i = index.get(f);
    if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
  }
  const vec = new Float64Array(model.vocab.length);
  let sum = 0;
  for (const [i, c] of counts) {
    const v = (1 + Math.log(c)) * model.idf[i];
    vec[i] = v;
    sum += v * v;
  }
  const n = Math.sqrt(sum);
  if (n > 0) for (let i = 0; i < vec.length; i++) vec[i] /= n;
  return vec;
}

function classify(text) {
  const m = state.model;
  const x = vectorize(text, m);
  const logits = m.classes.map((_, k) => {
    let s = m.intercept[k];
    const row = m.coef[k];
    for (let i = 0; i < x.length; i++) if (x[i]) s += row[i] * x[i];
    return s;
  });
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((v) => v / total);

  // which words pushed this decision — the reason a human can check
  const best = probs.indexOf(Math.max(...probs));
  const row = m.coef[best];
  const contrib = [];
  const index = m._index || (m._index = new Map(m.vocab.map((f, i) => [f, i])));
  const seen = new Set();
  for (const f of features(text)) {
    if (!f.startsWith("w:") || seen.has(f)) continue;
    seen.add(f);
    const i = index.get(f);
    if (i === undefined) continue;
    contrib.push({ token: f.slice(2), weight: row[i] * x[i] });
  }
  contrib.sort((a, b) => b.weight - a.weight);
  return {
    intent: m.classes[best],
    confidence: probs[best],
    probs,
    contributions: contrib.filter((c) => c.weight > 0).slice(0, 5),
  };
}

/* ------------------------------------------------------------------ reply composer */
function fillTemplate(template, opts) {
  let out = template;
  if (opts.name) out = out.replace(/\{name\}/g, opts.name);
  else out = out.replace(/يا \{name\}،\s*/g, "").replace(/،\s*\{name\}/g, "").replace(/\{name\}/g, "");
  out = out.replace(/\{order\}/g, opts.order || "—");
  out = out.replace(/\{fact\}/g, opts.fact || "");
  return out.replace(/\s+/g, " ").replace(/،\s*،/g, "،").trim();
}

function composeReply(intent, opts) {
  const spec = state.model.replies[intent];
  if (!spec) return "";
  const templates = spec.templates;
  const t = templates[state.templateIndex % templates.length];
  const fact = opts.customPolicy && opts.customPolicy.trim()
    ? opts.customPolicy.trim()
    : (state.model.verticals[opts.vertical] || {})[spec.fact_key] || "";
  return fillTemplate(t, { name: opts.name, order: opts.order, fact });
}

/* ------------------------------------------------------------------ i18n */
const STR = {
  ar: {
    tagline: "مساعد الردود للمتاجر الصغيرة — بيشتغل جوه المتصفح",
    badgeLocal: "بيشتغل على جهازك", badgeOffline: "بدون إنترنت", badgeNoKey: "بدون مفاتيح API",
    shop: "المتجر", vertical: "نوع النشاط", policy: "سياسة المتجر",
    order: "رقم الطلب", name: "اسم العميل (اختياري)",
    message: "رسالة العميل", placeholder: "الصق رسالة العميل هنا…",
    suggest: "اقترح رد", samples: "جرّب رسالة:", clear: "مسح",
    intent: "نوع الرسالة", confidence: "درجة الثقة",
    reply: "الرد المقترح", copy: "انسخ", copied: "اتنسخ", again: "صياغة تانية",
    why: "إيه اللي خلّى الموديل يختار النوع ده؟",
    whyHint: "الكلمات دي رجّحت الاختيار. الموديل صغير وبيشتغل على الجهاز، فبنساعد الموظف يشوف السبب.",
    handoffTitle: "الرد ده محتاج موظف يبص عليه قبل الإرسال",
    handoffMoney: "فيه فلوس أو قرار في الموضوع (استرجاع/تالف/ضمان/دفع).",
    handoffUnsure: "الموديل مش واثق في نوع الرسالة. حوّلها لموظف بدل ما تبعت رد غلط.",
    noHandoff: "الرد جاهز للإرسال.",
    evalTitle: "التقييم", evalRun: "شغّل التقييم على ٤٨ رسالة محجوزة",
    evalIntro: "الموديل اتدرب على ١٤٤ رسالة، والرسايل دي (٤٨) متشالت من التدريب خالص.",
    evalResult: "النتيجة", evalAccuracy: "الدقة", evalPerIntent: "لكل نوع",
    stats: "أرقام الموديل", trainRows: "رسايل التدريب", testRows: "رسايل الاختبار",
    classes: "أنواع الرسايل", features: "خصايص نصية",
    about: "عن المشروع",
    aboutText: "التاجر المصري الصغير بيرد على نفس الأسئلة عشرات المرات في اليوم. أدوات الرد بالذكاء الاصطناعي محتاجة اشتراك شهري بالدولار وكارت دولي، وبتبعت محادثات العملاء لسيرفر بره. ردّ بيعمل الشغل كله جوه المتصفح: مفيش سيرفر، مفيش مفتاح API، مفيش رسالة بتخرج من جهاز التاجر.",
    howTitle: "إزاي بيشتغل",
    how1: "تصنيف النية: موديل لوجستي متعدد الفئات على كلمات وثنائيات وحروف ثلاثية بعد تطبيع عربي كامل.",
    how2: "تركيب الرد: قوالب رد مكتوبة بلهجة مصرية + سياسة المتجر نفسها + رقم الطلب واسم العميل.",
    how3: "بوابة الثقة: لو الثقة قليلة أو الموضوع فيه فلوس، التطبيق بيطلب موظف بدل ما يبعت رد غلط.",
    limits: "حدود المشروع: البيانات مكتوبة يدويًا (١٩٢ رسالة) مش من محادثات حقيقية، والموديل خطي مش LLM — الهدف إنه يشتغل على أي جهاز من غير تكلفة.",
  },
  en: {
    tagline: "A reply desk for small shops — running inside the browser",
    badgeLocal: "On device", badgeOffline: "Offline", badgeNoKey: "No API keys",
    shop: "Shop", vertical: "Business type", policy: "Shop policy",
    order: "Order number", name: "Customer name (optional)",
    message: "Customer message", placeholder: "Paste the customer's message…",
    suggest: "Suggest reply", samples: "Try one:", clear: "Clear",
    intent: "Message type", confidence: "Confidence",
    reply: "Suggested reply", copy: "Copy", copied: "Copied", again: "Another wording",
    why: "What made the model pick this type?",
    whyHint: "These words pushed the decision. The model is small and runs on the device, so the agent can see the reason.",
    handoffTitle: "A human should look at this before sending",
    handoffMoney: "Money or a decision is involved (refund, damage, warranty, payment).",
    handoffUnsure: "The model is not confident about the type. Escalate instead of sending a wrong reply.",
    noHandoff: "Ready to send.",
    evalTitle: "Evaluation", evalRun: "Run the held-out 48 messages",
    evalIntro: "The model trained on 144 messages; these 48 were removed from training entirely.",
    evalResult: "Result", evalAccuracy: "Accuracy", evalPerIntent: "Per type",
    stats: "Model numbers", trainRows: "Training messages", testRows: "Test messages",
    classes: "Message types", features: "Text features",
    about: "About",
    aboutText: "A small Egyptian seller answers the same questions dozens of times a day. AI reply tools need a monthly card payment and send customer conversations to a server abroad. Radd does the work inside the browser: no server, no API key, nothing leaves the shop's device.",
    howTitle: "How it works",
    how1: "Intent model: a multinomial logistic regression over words, bigrams and character trigrams after full Arabic normalisation.",
    how2: "Reply composer: Egyptian-Arabic reply templates + the shop's own policy + order number and customer name.",
    how3: "Confidence gate: low confidence, or money in the thread, asks for a human instead of sending a wrong reply.",
    limits: "Limits: the data is hand-written (192 messages), not real chats, and the model is linear, not an LLM — the point is that it runs anywhere at zero cost.",
  },
};

function t(key) { return (STR[state.lang] && STR[state.lang][key]) || STR.ar[key] || key; }

function applyLang() {
  document.documentElement.lang = state.lang;
  document.documentElement.dir = state.lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    const value = t(key);
    if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") el.placeholder = value;
    else el.textContent = value;
  });
  document.getElementById("lang-toggle").textContent = state.lang === "ar" ? "EN" : "ع";
  render();
}

/* ------------------------------------------------------------------ rendering */
const SAMPLES = {
  ar: [
    "الاوردر اتأخر ٣ ايام ومحدش بيكلمني",
    "وصلني منتج مكسور والعلبة مفتوحة",
    "عايز فلوسي ترجع، المنتج مش عاجبني",
    "فيه كوبون خصم متاح؟",
    "عايز اطلب ٥٠ قطعه، فيه سعر جمله؟",
    "ينفع ادفع لما يوصل؟",
  ],
  en: [
    "الاوردر اتأخر ٣ ايام ومحدش بيكلمني",
    "وصلني منتج مكسور والعلبة مفتوحة",
    "عايز فلوسي ترجع، المنتج مش عاجبني",
    "فيه كوبون خصم متاح؟",
    "عايز اطلب ٥٠ قطعه، فيه سعر جمله؟",
    "ينفع ادفع لما يوصل؟",
  ],
};

function el(id) { return document.getElementById(id); }

function renderSamples() {
  const box = el("samples");
  box.innerHTML = "";
  SAMPLES.ar.forEach((s) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = s;
    b.onclick = () => { el("message").value = s; run(); };
    box.appendChild(b);
  });
}

function renderVerticals() {
  const sel = el("vertical");
  sel.innerHTML = "";
  Object.keys(state.model.verticals).forEach((v) => {
    const o = document.createElement("option");
    o.value = v; o.textContent = v;
    sel.appendChild(o);
  });
  sel.value = "ملابس";
  sel.onchange = () => { el("policy").value = ""; run(); };
}

function currentOptions() {
  return {
    vertical: el("vertical").value,
    customPolicy: el("policy").value,
    order: el("order").value.trim(),
    name: el("name").value.trim(),
  };
}

function run() {
  if (!state.model) return;
  const text = el("message").value.trim();
  if (!text) {
    el("result").classList.add("hidden");
    el("empty").classList.remove("hidden");
    return;
  }
  el("empty").classList.add("hidden");
  el("result").classList.remove("hidden");

  const res = classify(text);
  const opts = currentOptions();
  const labels = state.model.labels[res.intent];
  const handoffMoney = labels.handoff;
  const handoffUnsure = res.confidence < 0.45;

  el("intent-ar").textContent = state.lang === "ar" ? labels.ar : labels.en;
  el("intent-en").textContent = state.lang === "ar" ? labels.en : labels.ar;
  el("conf-value").textContent = Math.round(res.confidence * 100) + "%";
  el("conf-bar").style.width = Math.round(res.confidence * 100) + "%";

  const bars = el("probs");
  bars.innerHTML = "";
  state.model.classes
    .map((c, i) => ({ c, p: res.probs[i] }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 3)
    .forEach(({ c, p }) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `<span class="prob-name">${state.model.labels[c][state.lang === "ar" ? "ar" : "en"]}</span>
        <span class="prob-track"><span class="prob-fill" style="width:${Math.round(p * 100)}%"></span></span>
        <span class="prob-val">${Math.round(p * 100)}%</span>`;
      bars.appendChild(row);
    });

  el("reply-text").textContent = composeReply(res.intent, opts);

  const handoff = el("handoff");
  if (handoffMoney || handoffUnsure) {
    handoff.classList.remove("ok");
    el("handoff-title").textContent = t("handoffTitle");
    el("handoff-reason").textContent = handoffUnsure ? t("handoffUnsure") : t("handoffMoney");
  } else {
    handoff.classList.add("ok");
    el("handoff-title").textContent = t("noHandoff");
    el("handoff-reason").textContent = "";
  }

  const why = el("why-list");
  why.innerHTML = "";
  res.contributions.forEach((c) => {
    const li = document.createElement("li");
    li.innerHTML = `<b>${c.token}</b> <span class="w">+${c.weight.toFixed(2)}</span>`;
    why.appendChild(li);
  });
  if (!res.contributions.length) {
    const li = document.createElement("li");
    li.textContent = "—";
    why.appendChild(li);
  }

  state.lastIntent = res.intent;
  state.lastConfidence = res.confidence;
}

function render() {
  if (!state.model) return;
  applyStats();
  run();
}

function applyStats() {
  const e = state.model.eval;
  el("stat-train").textContent = e.train_rows;
  el("stat-test").textContent = e.test_rows;
  el("stat-classes").textContent = e.classes;
  el("stat-features").textContent = e.features;
  el("stat-cv").textContent = Math.round(e.cv_accuracy * 100) + "%";
  el("stat-test-acc").textContent = Math.round(e.test_accuracy * 100) + "%";
}

/* ------------------------------------------------------------------ live evaluation */
function runEval() {
  const m = state.model;
  const rows = m.test;
  let correct = 0;
  const per = {};
  rows.forEach((r) => {
    const res = classify(r.m);
    per[r.i] = per[r.i] || { n: 0, ok: 0 };
    per[r.i].n += 1;
    if (res.intent === r.i) { per[r.i].ok += 1; correct += 1; }
  });
  const acc = correct / rows.length;
  el("eval-acc").textContent = Math.round(acc * 100) + "%";
  const box = el("eval-per");
  box.innerHTML = "";
  Object.keys(per).sort().forEach((k) => {
    const pct = Math.round((per[k].ok / per[k].n) * 100);
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `<span class="prob-name">${m.labels[k][state.lang === "ar" ? "ar" : "en"]}</span>
      <span class="prob-track"><span class="prob-fill" style="width:${pct}%"></span></span>
      <span class="prob-val">${pct}%</span>`;
    box.appendChild(row);
  });
  el("eval-result").classList.remove("hidden");
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  const res = await fetch("model.json");
  state.model = await res.json();
  renderVerticals();
  renderSamples();
  applyLang();

  el("message").addEventListener("input", () => { state.templateIndex = 0; run(); });
  ["vertical", "policy", "order", "name"].forEach((id) => {
    el(id).addEventListener("input", () => { state.templateIndex = 0; run(); });
  });
  el("suggest").onclick = () => { state.templateIndex = 0; run(); };
  el("again").onclick = () => { state.templateIndex += 1; run(); };
  el("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(el("reply-text").textContent);
      el("copy").textContent = t("copied");
      setTimeout(() => { el("copy").textContent = t("copy"); }, 1200);
    } catch (e) { /* clipboard blocked — the text is selectable anyway */ }
  };
  el("clear").onclick = () => { el("message").value = ""; run(); };
  el("lang-toggle").onclick = () => { state.lang = state.lang === "ar" ? "en" : "ar"; applyLang(); };
  el("eval-run").onclick = runEval;
  el("message").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run();
  });
  run();
}

boot();
