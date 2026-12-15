/* SalesAgent AI — 7-Page Enterprise SaaS Frontend Controller */

const state = {
  config: null,
  activePage: "overview",
  storyboard: null,
  storyboardApproved: false,
  selectedSceneIdx: 0,
  activeJobId: null,
  jobPollTimer: null,
  qaHistory: [],
  lastQaAnswer: "",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const PAGE_TITLES = {
  overview: "Overview",
  studio: "Video Studio",
  "live-sales": "Live AI Sales",
  leads: "Leads & Prospects",
  "knowledge-base": "Knowledge Base",
  analytics: "Analytics",
  settings: "Settings",
};

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtDate(ts) {
  if (!ts) return "-";
  return new Date(Number(ts) * 1000).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function showToast(msg, variant = "info") {
  const wrap = $("#toast-container");
  const el = document.createElement("div");
  el.className = `toast ${variant === "error" ? "error" : variant === "success" ? "success" : ""}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const ct = res.headers.get("content-type") || "";
  const body = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof body === "object" && body?.detail ? body.detail : `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return body;
}

function getProductName(productKey) {
  return state.config?.products?.find((p) => p.key === productKey)?.name || productKey;
}

/* --------------------------------------------------------------------------
 * Navigation & Responsive Sidebar
 * -------------------------------------------------------------------------- */
function navigateTo(page) {
  if (!PAGE_TITLES[page]) return;
  state.activePage = page;
  $$(".nav-item[data-page]").forEach((btn) => btn.classList.toggle("active", btn.dataset.page === page));
  $$(".page-view").forEach((view) => view.classList.toggle("active", view.id === `page-${page}`));
  $("#header-page-title").textContent = PAGE_TITLES[page];
  $("#header-breadcrumb").textContent = PAGE_TITLES[page];
  closeMobileSidebar();

  if (page === "overview") loadOverview();
  if (page === "studio") loadVideoLibrary();
  if (page === "live-sales") loadLeadsDropdown();
  if (page === "leads") loadLeads();
  if (page === "knowledge-base") loadKBPage();
  if (page === "analytics") loadAnalytics();
  if (page === "settings") loadSettingsPage();
}

function closeMobileSidebar() {
  $("#app-sidebar").classList.remove("open");
  $("#sidebar-backdrop").classList.add("hidden");
}

$("#btn-mobile-menu").addEventListener("click", () => {
  $("#app-sidebar").classList.toggle("open");
  $("#sidebar-backdrop").classList.toggle("hidden");
});
$("#sidebar-backdrop").addEventListener("click", closeMobileSidebar);

$$(".nav-item[data-page]").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.page));
});

$$("[data-jump]").forEach((el) => {
  el.addEventListener("click", () => navigateTo(el.dataset.jump));
});

$("#btn-header-new-demo").addEventListener("click", () => navigateTo("studio"));

/* --------------------------------------------------------------------------
 * Initialization
 * -------------------------------------------------------------------------- */
async function initApp() {
  try {
    state.config = await apiFetch("/api/config");
    populateAllSelects();
    updateSidebarAIStatus();
    await Promise.all([loadOverview(), loadVideoLibrary(), loadLeadsDropdown(), loadKBPage()]);
  } catch (err) {
    showToast(`Failed to load workspace: ${err.message}`, "error");
  }
}

function populateAllSelects(selectedProductKey = null) {
  const { products, voices, presentation_styles, industries, buyer_personas, settings } = state.config;
  const prodOptions = products.map((p) => `<option value="${escapeHtml(p.key)}">${escapeHtml(p.name)}</option>`).join("");

  const prevOv = $("#overview-product-filter").value;
  const prevSt = selectedProductKey || $("#st-product").value;
  const prevQa = selectedProductKey || $("#qa-product").value;
  const prevLd = $("#ld-filter-product").value;
  const prevKb = selectedProductKey || $("#kb-product-select").value;
  const prevRag = selectedProductKey || $("#rag-exp-product").value;
  const prevNewLead = selectedProductKey || $("#new-lead-product").value;

  $("#overview-product-filter").innerHTML = `<option value="all">All Products</option>${prodOptions}`;
  $("#st-product").innerHTML = prodOptions;
  $("#qa-product").innerHTML = prodOptions;
  $("#ld-filter-product").innerHTML = `<option value="all">All Products</option>${prodOptions}`;
  $("#kb-product-select").innerHTML = prodOptions;
  $("#rag-exp-product").innerHTML = prodOptions;
  $("#new-lead-product").innerHTML = prodOptions;

  const hasKey = (k) => products.some((p) => p.key === k);
  if (prevOv && (prevOv === "all" || hasKey(prevOv))) $("#overview-product-filter").value = prevOv;
  if (prevSt && hasKey(prevSt)) $("#st-product").value = prevSt;
  if (prevQa && hasKey(prevQa)) $("#qa-product").value = prevQa;
  if (prevLd && (prevLd === "all" || hasKey(prevLd))) $("#ld-filter-product").value = prevLd;
  if (prevKb && hasKey(prevKb)) $("#kb-product-select").value = prevKb;
  if (prevRag && hasKey(prevRag)) $("#rag-exp-product").value = prevRag;
  if (prevNewLead && hasKey(prevNewLead)) $("#new-lead-product").value = prevNewLead;

  $("#st-persona").innerHTML = buyer_personas.map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join("");
  const indOptions = industries.map((i) => `<option value="${escapeHtml(i)}">${escapeHtml(i)}</option>`).join("");
  $("#st-industry").innerHTML = indOptions;
  if ($("#new-prod-industry")) $("#new-prod-industry").innerHTML = `${indOptions}<option value="Other">Other</option>`;

  const styleOptions = Object.entries(presentation_styles)
    .map(([k, label]) => `<option value="${escapeHtml(k)}">${escapeHtml(label)}</option>`)
    .join("");
  $("#st-style").innerHTML = styleOptions;
  $("#set-default-style").innerHTML = styleOptions;

  const voiceOptions = Object.entries(voices)
    .map(([label, id]) => `<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`)
    .join("");
  $("#st-voice").innerHTML = voiceOptions;
  $("#set-default-voice").innerHTML = voiceOptions;

  const presenterOptions = Object.entries(state.config.presenters || {})
    .map(([k, p]) => `<option value="${escapeHtml(k)}">${escapeHtml(p.label)}</option>`)
    .join("");
  $("#st-presenter").innerHTML = presenterOptions;
  $("#qa-presenter-select").innerHTML = presenterOptions;

  if (settings?.default_voice) $("#st-voice").value = settings.default_voice;
  if (settings?.default_presentation_style) $("#st-style").value = settings.default_presentation_style;
  if (settings?.workspace_name) $("#header-workspace-badge").textContent = settings.workspace_name;

  syncStudioProductDefaults();
  updatePresenterPreviews();
  syncLiveSalesQuestions();
}

function updateSidebarAIStatus() {
  const dot = $("#sidebar-llm-dot");
  const statusEl = $("#sidebar-llm-status");
  const modelEl = $("#sidebar-llm-model");
  if (state.config.has_server_api_key) {
    dot.className = "status-indicator online";
    statusEl.textContent = "Gemini AI Connected";
    modelEl.textContent = `${state.config.llm_model} + Hybrid RAG`;
  } else {
    dot.className = "status-indicator offline";
    statusEl.textContent = "Offline RAG Mode";
    modelEl.textContent = "BM25 + TF-IDF Active";
  }
}

/* --------------------------------------------------------------------------
 * PAGE 1: OVERVIEW DASHBOARD
 * -------------------------------------------------------------------------- */
$("#overview-product-filter").addEventListener("change", loadOverview);

async function loadOverview() {
  try {
    const prod = $("#overview-product-filter").value || "all";
    const data = await apiFetch(`/api/overview?product_key=${encodeURIComponent(prod)}`);
    $("#ov-kpi-videos").textContent = data.kpis.total_videos;
    $("#ov-kpi-docs").textContent = data.kpis.total_documents;
    $("#ov-kpi-chunks").textContent = `${data.kpis.total_chunks} indexed chunks`;
    $("#ov-kpi-leads").textContent = data.kpis.active_leads;
    $("#ov-kpi-questions").textContent = data.kpis.total_questions;

    renderBarChart("#ov-trend-chart", data.video_trend_7d);

    const vidWrap = $("#ov-recent-videos");
    if (!data.recent_videos?.length) {
      vidWrap.innerHTML = '<div class="empty-box"><p>No videos generated yet. Open Video Studio to create one.</p></div>';
    } else {
      vidWrap.innerHTML = `
        <table class="data-table">
          <thead><tr><th>File</th><th>Size</th><th>Created</th><th>Action</th></tr></thead>
          <tbody>
            ${data.recent_videos
              .map(
                (v) => `
              <tr>
                <td><strong>${escapeHtml(v.filename)}</strong></td>
                <td>${v.size_kb} KB</td>
                <td>${fmtDate(v.modified_ts)}</td>
                <td>
                  <button type="button" class="link-action ov-play-vid" data-url="${escapeHtml(v.video_url)}" data-dl="${escapeHtml(v.download_url)}" data-name="${escapeHtml(v.filename)}" data-size="${v.size_kb}">Preview</button>
                  &middot;
                  <a class="link-action" href="${escapeHtml(v.download_url)}" download>Download</a>
                </td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
      $$(".ov-play-vid").forEach((btn) => {
        btn.addEventListener("click", () => {
          navigateTo("studio");
          loadStudioVideoPlayer(btn.dataset.url, btn.dataset.dl, btn.dataset.name, `${btn.dataset.size} KB`);
        });
      });
    }

    const actWrap = $("#ov-activity-feed");
    const items = [];
    (data.pending_leads || []).forEach((l) => {
      items.push({
        text: `Follow-up (${l.follow_up_status}): ${l.name} · ${l.company} (${getProductName(l.product_id)})`,
        ts: l.last_interaction_at,
      });
    });
    (data.recent_activity || []).forEach((a) => {
      items.push({ text: a.summary, ts: a.created_at });
    });

    if (!items.length) {
      actWrap.innerHTML = '<div class="empty-box"><p>No recorded activity yet.</p></div>';
    } else {
      actWrap.innerHTML = items
        .slice(0, 8)
        .map((it) => `<div class="activity-item"><span>${escapeHtml(it.text)}</span><small>${fmtDate(it.ts)}</small></div>`)
        .join("");
    }
  } catch (err) {
    showToast(`Overview load error: ${err.message}`, "error");
  }
}

function renderBarChart(selector, series) {
  const el = $(selector);
  if (!series?.length) {
    el.innerHTML = '<div class="empty-box" style="width:100%"><p>No data available.</p></div>';
    return;
  }
  const maxVal = Math.max(1, ...series.map((d) => d.count));
  el.innerHTML = series
    .map((d) => {
      const pct = Math.max(6, Math.round((d.count / maxVal) * 100));
      return `
        <div class="bar-col">
          <span class="bar-val">${d.count}</span>
          <div class="bar-fill" style="height: ${pct}%;" title="${escapeHtml(d.date)}: ${d.count}"></div>
          <span class="bar-lbl">${escapeHtml(d.label)}</span>
        </div>
      `;
    })
    .join("");
}

/* --------------------------------------------------------------------------
 * PAGE 2: VIDEO STUDIO
 * -------------------------------------------------------------------------- */
$("#st-product").addEventListener("change", syncStudioProductDefaults);
$("#st-style").addEventListener("change", updateStudioStylePreview);
$("#st-voice").addEventListener("change", updatePresenterPreviews);
$("#st-presenter").addEventListener("change", updatePresenterPreviews);
$("#qa-presenter-select").addEventListener("change", updatePresenterPreviews);

function resolvePresenterMeta(voice, presenterVal) {
  let gender = presenterVal;
  if (gender !== "male" && gender !== "female") {
    const low = (voice || "").toLowerCase();
    gender = low.includes("guy") || low.includes("ryan") || low.includes("prabhat") ? "male" : "female";
  }
  return gender === "male"
    ? { gender: "male", image: "/static/assets/presenter_male.png", label: "Male Solutions Architect" }
    : { gender: "female", image: "/static/assets/presenter_female.png", label: "Female Executive Presenter" };
}

function updatePresenterPreviews() {
  const voice = $("#st-voice")?.value || state.config?.default_voice;
  const stMeta = resolvePresenterMeta(voice, $("#st-presenter")?.value || "auto");
  $("#st-prev-avatar-img").src = stMeta.image;
  $("#st-prev-avatar-name").textContent = stMeta.label.toUpperCase();

  const qaMeta = resolvePresenterMeta(voice, $("#qa-presenter-select")?.value || "auto");
  $("#qa-presenter-img").src = qaMeta.image;
  $("#qa-presenter-role").textContent = qaMeta.label;
}

function syncStudioProductDefaults() {
  const key = $("#st-product").value;
  const prod = state.config?.products?.find((p) => p.key === key);
  if (!prod) return;
  $("#st-topic").value = prod.default_topic;
  $("#st-prev-brand").textContent = prod.name.toUpperCase();
  if ($("#st-product-meta")) {
    $("#st-product-meta").textContent = `${prod.industry} · ${prod.tagline}`;
  }
  const indSelect = $("#st-industry");
  if (indSelect && Array.from(indSelect.options).some((o) => o.value === prod.industry)) {
    indSelect.value = prod.industry;
  }
  updateStudioStylePreview();
}

function updateStudioStylePreview() {
  const styleKey = $("#st-style").value || "ai_presenter";
  const label = state.config?.presentation_styles?.[styleKey] || "Audio-Reactive AI Presenter";
  $("#st-preview-style-label").textContent = label;
  $("#st-prev-avatar-box").classList.toggle("hidden", styleKey !== "ai_presenter");
}

function setStoryboardApproval(approved) {
  state.storyboardApproved = approved;
  const approveBtn = $("#btn-approve-storyboard");
  const renderBtn = $("#btn-render-video");
  if (!state.storyboard?.scenes?.length) {
    approveBtn.classList.add("hidden");
    renderBtn.disabled = true;
    renderBtn.textContent = "Approve Storyboard First to Generate Video";
    return;
  }
  approveBtn.classList.remove("hidden");
  if (approved) {
    approveBtn.textContent = "Storyboard Approved";
    approveBtn.className = "btn btn-secondary btn-sm";
    renderBtn.disabled = false;
    renderBtn.textContent = "Generate MP4 Video";
  } else {
    approveBtn.textContent = "Approve Storyboard";
    approveBtn.className = "btn btn-primary btn-sm";
    renderBtn.disabled = true;
    renderBtn.textContent = "Approve Storyboard to Enable Video Generation";
  }
}

$("#btn-approve-storyboard").addEventListener("click", () => {
  setStoryboardApproval(!state.storyboardApproved);
  if (state.storyboardApproved) showToast("Storyboard approved — ready to generate video.", "success");
});

$("#btn-generate-storyboard").addEventListener("click", async () => {
  const btn = $("#btn-generate-storyboard");
  btn.disabled = true;
  btn.textContent = "Planning Storyboard...";
  try {
    const data = await apiFetch("/api/storyboard", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#st-product").value,
        persona: $("#st-persona").value,
        industry: $("#st-industry").value,
        company_name: $("#st-company").value.trim(),
        challenges: $("#st-challenges").value.trim(),
        topic: $("#st-topic").value.trim() || "Product Overview & ROI",
        num_scenes: Number($("#st-scenes").value),
        presentation_style: $("#st-style").value,
      }),
    });
    state.storyboard = data;
    state.selectedSceneIdx = 0;
    setStoryboardApproval(false);
    $("#st-strategy-note").textContent = data.persona_strategy || "Review, edit, and approve slides before rendering.";
    const mb = $("#st-mode-badge");
    mb.textContent = data.mode;
    mb.classList.remove("hidden");
    renderStoryboardEditor();
    showToast(`Generated ${data.scenes.length} persona-tailored slides`, "success");
  } catch (err) {
    showToast(`Storyboard error: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Storyboard";
  }
});

function renderStoryboardEditor() {
  const wrap = $("#st-storyboard-list");
  const scenes = state.storyboard?.scenes || [];
  if (!scenes.length) {
    wrap.innerHTML = '<div class="empty-box"><strong>No slides</strong><p>Click Generate Storyboard to create slides.</p></div>';
    setStoryboardApproval(false);
    return;
  }

  wrap.innerHTML = scenes
    .map((sc, idx) => {
      const selected = idx === state.selectedSceneIdx;
      const cites = (sc.citations?.length ? sc.citations : (sc.sources || []).map((s) => ({ source: s })))
        .map((c) => {
          const meta = [c.source, c.section, c.page_number ? `p.${c.page_number}` : ""].filter(Boolean).join(" · ");
          return `<span class="badge badge-neutral">${escapeHtml(meta)}</span>`;
        })
        .join("");
      return `
        <div class="slide-edit-card ${selected ? "selected" : ""}" data-idx="${idx}">
          <div class="slide-edit-head">
            <div class="inline-controls">
              <span class="badge badge-info">Slide ${idx + 1}</span>
              <span class="badge badge-neutral">${escapeHtml(sc.visual_badge)}</span>
            </div>
            <div class="slide-edit-actions">
              <button type="button" class="btn btn-secondary btn-sm act-regen" data-idx="${idx}">Regenerate</button>
              <button type="button" class="btn btn-secondary btn-sm act-up" data-idx="${idx}" ${idx === 0 ? "disabled" : ""}>Up</button>
              <button type="button" class="btn btn-secondary btn-sm act-down" data-idx="${idx}" ${idx === scenes.length - 1 ? "disabled" : ""}>Down</button>
              <button type="button" class="btn btn-danger btn-sm act-del" data-idx="${idx}" ${scenes.length <= 1 ? "disabled" : ""}>Delete</button>
            </div>
          </div>

          <div class="form-row-2" style="margin-bottom: 0.5rem;">
            <div class="form-group">
              <label>Slide Title</label>
              <input type="text" class="form-input sc-field" data-idx="${idx}" data-field="slide_title" value="${escapeHtml(sc.slide_title)}" />
            </div>
            <div class="form-group">
              <label>Highlight Metric</label>
              <input type="text" class="form-input sc-field" data-idx="${idx}" data-field="highlight_metric" value="${escapeHtml(sc.highlight_metric)}" />
            </div>
          </div>

          <div class="form-group" style="margin-bottom: 0.5rem;">
            <label>Bullet Points (one per line)</label>
            <textarea class="form-textarea sc-bullets" data-idx="${idx}" rows="3">${escapeHtml((sc.bullet_points || []).join("\n"))}</textarea>
          </div>

          <div class="form-group">
            <label>Narration Script</label>
            <textarea class="form-textarea sc-field" data-idx="${idx}" data-field="narration_script" rows="3">${escapeHtml(sc.narration_script)}</textarea>
          </div>

          <div class="citation-chips">${cites}</div>
        </div>
      `;
    })
    .join("");

  $$(".slide-edit-card").forEach((card) => {
    card.addEventListener("click", (e) => {
      if (e.target.closest("button, input, textarea")) return;
      state.selectedSceneIdx = Number(card.dataset.idx);
      $$(".slide-edit-card").forEach((c, i) => c.classList.toggle("selected", i === state.selectedSceneIdx));
      updateLiveSlideCanvas(state.storyboard.scenes[state.selectedSceneIdx]);
    });
  });

  $$(".sc-field").forEach((inp) => {
    inp.addEventListener("input", () => {
      const idx = Number(inp.dataset.idx);
      state.storyboard.scenes[idx][inp.dataset.field] = inp.value;
      setStoryboardApproval(false);
      if (idx === state.selectedSceneIdx) updateLiveSlideCanvas(state.storyboard.scenes[idx]);
    });
  });

  $$(".sc-bullets").forEach((ta) => {
    ta.addEventListener("input", () => {
      const idx = Number(ta.dataset.idx);
      state.storyboard.scenes[idx].bullet_points = ta.value.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, 4);
      setStoryboardApproval(false);
      if (idx === state.selectedSceneIdx) updateLiveSlideCanvas(state.storyboard.scenes[idx]);
    });
  });

  $$(".act-up").forEach((b) =>
    b.addEventListener("click", () => moveScene(Number(b.dataset.idx), -1))
  );
  $$(".act-down").forEach((b) =>
    b.addEventListener("click", () => moveScene(Number(b.dataset.idx), 1))
  );
  $$(".act-del").forEach((b) =>
    b.addEventListener("click", () => {
      const idx = Number(b.dataset.idx);
      state.storyboard.scenes.splice(idx, 1);
      state.storyboard.scenes.forEach((s, i) => (s.scene_number = i + 1));
      state.selectedSceneIdx = Math.min(state.selectedSceneIdx, state.storyboard.scenes.length - 1);
      setStoryboardApproval(false);
      renderStoryboardEditor();
    })
  );
  $$(".act-regen").forEach((b) =>
    b.addEventListener("click", () => regenerateSlide(Number(b.dataset.idx), b))
  );

  updateLiveSlideCanvas(scenes[state.selectedSceneIdx]);
}

function moveScene(idx, delta) {
  const scenes = state.storyboard.scenes;
  const target = idx + delta;
  if (target < 0 || target >= scenes.length) return;
  [scenes[idx], scenes[target]] = [scenes[target], scenes[idx]];
  scenes.forEach((s, i) => (s.scene_number = i + 1));
  state.selectedSceneIdx = target;
  setStoryboardApproval(false);
  renderStoryboardEditor();
}

async function regenerateSlide(idx, btn) {
  btn.disabled = true;
  btn.textContent = "Regenerating...";
  try {
    const res = await apiFetch("/api/storyboard/regenerate-scene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#st-product").value,
        scene_number: idx + 1,
        persona: $("#st-persona").value,
        industry: $("#st-industry").value,
        company_name: $("#st-company").value.trim(),
        topic: $("#st-topic").value.trim(),
      }),
    });
    state.storyboard.scenes[idx] = res.scene;
    state.selectedSceneIdx = idx;
    setStoryboardApproval(false);
    renderStoryboardEditor();
    showToast(`Regenerated Slide ${idx + 1}`, "success");
  } catch (err) {
    showToast(`Regenerate failed: ${err.message}`, "error");
  }
}

function updateLiveSlideCanvas(scene) {
  if (!scene) return;
  const total = state.storyboard?.scenes?.length || 1;
  $("#st-prev-num").textContent = `SLIDE ${scene.scene_number || 1} / ${total}`;
  $("#st-prev-badge").textContent = scene.visual_badge || "SCENE";
  $("#st-prev-title").textContent = scene.slide_title || "";
  $("#st-prev-sub").textContent = scene.subtitle || "";
  $("#st-prev-metric").textContent = scene.highlight_metric || "KB Verified";
  $("#st-prev-bullets").innerHTML = (scene.bullet_points || []).map((b) => `<li>${escapeHtml(b)}</li>`).join("");
}

$("#btn-render-video").addEventListener("click", async () => {
  if (!state.storyboardApproved || !state.storyboard?.scenes?.length) return;
  const btn = $("#btn-render-video");
  btn.disabled = true;
  btn.textContent = "Submitting Render Job...";
  try {
    const res = await apiFetch("/api/render-video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#st-product").value,
        title: state.storyboard.title,
        target_persona: $("#st-persona").value,
        industry: $("#st-industry").value,
        company_name: $("#st-company").value.trim(),
        presentation_style: $("#st-style").value,
        voice: $("#st-voice").value,
        presenter_gender: $("#st-presenter").value,
        include_intro_outro: $("#st-intro-outro").checked,
        include_captions: $("#st-captions").checked,
        scenes: state.storyboard.scenes,
      }),
    });
    startJobPolling(res.job_id);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "Generate MP4 Video";
    showToast(`Render start failed: ${err.message}`, "error");
  }
});

$("#btn-retry-job").addEventListener("click", async () => {
  if (!state.activeJobId) return;
  try {
    await apiFetch(`/api/jobs/${state.activeJobId}/retry`, { method: "POST" });
    $("#btn-retry-job").classList.add("hidden");
    startJobPolling(state.activeJobId);
  } catch (err) {
    showToast(`Retry failed: ${err.message}`, "error");
  }
});

function startJobPolling(jobId) {
  state.activeJobId = jobId;
  if (state.jobPollTimer) clearInterval(state.jobPollTimer);
  $("#st-job-box").classList.remove("hidden");
  $("#btn-retry-job").classList.add("hidden");
  let pollErrors = 0;

  state.jobPollTimer = setInterval(async () => {
    try {
      const job = await apiFetch(`/api/jobs/${jobId}`);
      pollErrors = 0;
      const pct = Math.round((job.progress || 0) * 100);
      $("#st-job-badge").textContent = job.status;
      $("#st-job-badge").className = `badge ${
        job.status === "completed" ? "badge-success" : job.status === "failed" ? "badge-danger" : "badge-info"
      }`;
      $("#st-job-pct").textContent = `${pct}%`;
      $("#st-job-fill").style.width = `${pct}%`;
      $("#st-job-msg").textContent = job.stage_message || job.status;

      if (job.status === "completed") {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        $("#btn-render-video").disabled = false;
        $("#btn-render-video").textContent = "Generate MP4 Video";
        loadStudioVideoPlayer(job.video_url, job.download_url, job.filename, `${job.size_kb} KB · 1280x720 MP4`);
        loadVideoLibrary();
        showToast("HD MP4 video ready!", "success");
      } else if (job.status === "failed") {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        $("#btn-render-video").disabled = false;
        $("#btn-render-video").textContent = "Generate MP4 Video";
        $("#btn-retry-job").classList.remove("hidden");
        $("#st-job-msg").textContent = job.error_message || "Render failed";
        showToast("Video render failed — click Retry Job to try again.", "error");
      }
    } catch (err) {
      pollErrors += 1;
      if (pollErrors >= 5) {
        clearInterval(state.jobPollTimer);
        state.jobPollTimer = null;
        $("#btn-render-video").disabled = false;
        $("#btn-render-video").textContent = "Generate MP4 Video";
        showToast(`Polling error: ${err.message}`, "error");
      }
    }
  }, 1200);
}

function loadStudioVideoPlayer(url, downloadUrl, name, meta = "") {
  $("#st-video-wrap").classList.remove("hidden");
  const player = $("#st-video-player");
  player.src = `${url}?t=${Date.now()}`;
  player.load();
  $("#st-video-name").textContent = name;
  $("#st-video-meta").textContent = meta;
  $("#st-video-download").href = downloadUrl;
}

$("#btn-refresh-videos").addEventListener("click", loadVideoLibrary);

async function loadVideoLibrary() {
  try {
    const data = await apiFetch("/api/videos");
    const list = $("#st-video-library");
    if (!data.videos?.length) {
      list.innerHTML = '<div class="empty-box"><p>No rendered videos yet.</p></div>';
      return;
    }
    list.innerHTML = data.videos
      .map(
        (v) => `
      <div class="video-lib-row">
        <div>
          <strong>${escapeHtml(v.filename)}</strong>
          <small>${escapeHtml(getProductName(v.product_id))} · ${v.size_kb} KB · ${fmtDate(v.modified_ts)}</small>
        </div>
        <div class="inline-controls">
          <button type="button" class="btn btn-secondary btn-sm lib-play" data-url="${escapeHtml(v.video_url)}" data-dl="${escapeHtml(v.download_url)}" data-name="${escapeHtml(v.filename)}" data-size="${v.size_kb}">Play</button>
          <a href="${escapeHtml(v.download_url)}" class="btn btn-secondary btn-sm" download>MP4</a>
          <button type="button" class="btn btn-danger btn-sm lib-del" data-name="${escapeHtml(v.filename)}">Del</button>
        </div>
      </div>`
      )
      .join("");

    $$(".lib-play").forEach((b) =>
      b.addEventListener("click", () => loadStudioVideoPlayer(b.dataset.url, b.dataset.dl, b.dataset.name, `${b.dataset.size} KB`))
    );
    $$(".lib-del").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!confirm(`Delete video ${b.dataset.name}?`)) return;
        await apiFetch(`/api/videos/${encodeURIComponent(b.dataset.name)}`, { method: "DELETE" });
        loadVideoLibrary();
        showToast("Video deleted");
      })
    );
  } catch (err) {
    showToast(`Video library error: ${err.message}`, "error");
  }
}

/* --------------------------------------------------------------------------
 * PAGE 3: LIVE AI SALES
 * -------------------------------------------------------------------------- */
$("#qa-product").addEventListener("change", () => {
  syncLiveSalesQuestions();
  clearLiveChat();
});

function syncLiveSalesQuestions() {
  const key = $("#qa-product").value;
  const prod = state.config?.products?.find((p) => p.key === key);
  const wrap = $("#qa-suggested-chips");
  if (!prod) return;
  wrap.innerHTML = prod.sample_questions
    .map((q) => `<button type="button" class="chip-btn">${escapeHtml(q)}</button>`)
    .join("");
  $$("#qa-suggested-chips .chip-btn").forEach((b) => b.addEventListener("click", () => sendLiveQuestion(b.textContent)));
}

function clearLiveChat() {
  state.qaHistory = [];
  state.lastQaAnswer = "";
  $("#qa-chat-messages").innerHTML =
    '<div class="chat-bubble assistant">Conversation cleared. Ask any product question grounded in the selected Knowledge Base.</div>';
  $("#qa-abstention-alert").classList.add("hidden");
  $("#qa-video-box").classList.add("hidden");
  $("#qa-followup-box").classList.add("hidden");
  $("#qa-evidence-list").innerHTML = '<div class="empty-box"><p>Supporting citations will appear here.</p></div>';
  $("#qa-evidence-count").textContent = "0 sources";
}

$("#btn-clear-chat").addEventListener("click", clearLiveChat);
$("#btn-copy-last-answer").addEventListener("click", () => {
  if (!state.lastQaAnswer) return showToast("No answer to copy yet.");
  navigator.clipboard?.writeText(state.lastQaAnswer);
  showToast("Answer copied to clipboard", "success");
});

$("#qa-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#qa-input").value.trim();
  if (!q) return;
  $("#qa-input").value = "";
  sendLiveQuestion(q);
});

async function sendLiveQuestion(question) {
  const btn = $("#btn-qa-send");
  btn.disabled = true;
  btn.textContent = "Thinking...";

  const thread = $("#qa-chat-messages");
  const uEl = document.createElement("div");
  uEl.className = "chat-bubble user";
  uEl.textContent = question;
  thread.appendChild(uEl);
  thread.scrollTop = thread.scrollHeight;

  const leadVal = $("#qa-lead").value;
  try {
    const res = await apiFetch("/api/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#qa-product").value,
        question,
        chat_history: state.qaHistory,
        voice: $("#st-voice")?.value || state.config.default_voice,
        presenter_gender: $("#qa-presenter-select")?.value || "auto",
        render_video: $("#qa-render-video").checked,
        include_captions: $("#qa-captions-toggle").checked,
        lead_id: leadVal ? Number(leadVal) : null,
      }),
    });

    state.qaHistory.push({ role: "user", content: question });
    state.qaHistory.push({ role: "assistant", content: res.spoken_answer });
    state.lastQaAnswer = res.spoken_answer;

    const aEl = document.createElement("div");
    aEl.className = "chat-bubble assistant";
    aEl.textContent = res.spoken_answer;
    thread.appendChild(aEl);
    thread.scrollTop = thread.scrollHeight;

    $("#qa-stage-title").textContent = res.slide_title;
    $("#qa-slide-badge").textContent = res.visual_badge;
    $("#qa-intent-pill").textContent = `Intent: ${res.detected_intent}`;
    $("#qa-slide-headline").textContent = res.slide_title;
    $("#qa-slide-bullets").innerHTML = (res.bullet_points || []).map((b) => `<li>${escapeHtml(b)}</li>`).join("");
    $("#qa-slide-metric").textContent = res.highlight_metric;
    $("#qa-mode-label").textContent = `${res.mode} · ${res.response_time_ms} ms`;

    $("#qa-abstention-alert").classList.toggle("hidden", res.grounded !== false);

    if (res.follow_up_recommendation) {
      $("#qa-followup-box").classList.remove("hidden");
      $("#qa-followup-text").textContent = res.follow_up_recommendation;
    }

    if (res.video_url) {
      $("#qa-video-box").classList.remove("hidden");
      const vp = $("#qa-video-player");
      vp.src = `${res.video_url}?t=${Date.now()}`;
      vp.load();
      vp.play().catch(() => {});
      $("#qa-video-download").href = res.download_url;
    } else {
      $("#qa-video-box").classList.add("hidden");
    }

    renderEvidenceCards("#qa-evidence-list", res.sources);
    $("#qa-evidence-count").textContent = `${res.sources?.length || 0} sources`;
  } catch (err) {
    showToast(`Q&A error: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Send";
  }
}

function renderEvidenceCards(selector, sources) {
  const el = $(selector);
  if (!sources?.length) {
    el.innerHTML = '<div class="empty-box"><p>No matching chunks retrieved above threshold.</p></div>';
    return;
  }
  el.innerHTML = sources
    .map((s) => {
      const badgeCls = s.relevance_label === "High" ? "badge-success" : s.relevance_label === "Medium" ? "badge-info" : "badge-warning";
      const pageTxt = s.page_number ? ` · Page ${s.page_number}` : "";
      return `
        <div class="evidence-card">
          <div class="evidence-head">
            <strong>${escapeHtml(s.source)}${escapeHtml(pageTxt)} · ${escapeHtml(s.section)}</strong>
            <span class="badge ${badgeCls}">${escapeHtml(s.relevance_label || "Match")}</span>
          </div>
          <div class="evidence-scores">
            Rerank: ${Number(s.rerank_score ?? s.score ?? 0).toFixed(3)} · Dense: ${Number(s.dense_score ?? 0).toFixed(3)} · BM25: ${Number(s.bm25_score ?? 0).toFixed(3)}
          </div>
          <p>${escapeHtml(s.excerpt || s.text || "")}</p>
        </div>
      `;
    })
    .join("");
}

/* --------------------------------------------------------------------------
 * PAGE 4: LEADS & PROSPECTS CRM
 * -------------------------------------------------------------------------- */
$("#ld-search").addEventListener("input", loadLeads);
$("#ld-filter-product").addEventListener("change", loadLeads);
$("#ld-filter-status").addEventListener("change", loadLeads);

async function loadLeadsDropdown() {
  try {
    const data = await apiFetch("/api/leads");
    const sel = $("#qa-lead");
    const current = sel.value;
    sel.innerHTML =
      '<option value="">Anonymous Prospect</option>' +
      data.leads.map((l) => `<option value="${l.id}">${escapeHtml(l.name)} (${escapeHtml(l.company)})</option>`).join("");
    if (current) sel.value = current;
  } catch {}
}

async function loadLeads() {
  try {
    const q = $("#ld-search").value.trim();
    const p = $("#ld-filter-product").value;
    const s = $("#ld-filter-status").value;
    const data = await apiFetch(`/api/leads?search=${encodeURIComponent(q)}&product_id=${encodeURIComponent(p)}&status=${encodeURIComponent(s)}`);

    $("#ld-kpi-total").textContent = data.summary.total;
    $("#ld-kpi-new").textContent = data.summary.new_leads;
    $("#ld-kpi-high").textContent = data.summary.high_interest;
    $("#ld-kpi-pending").textContent = data.summary.follow_ups_pending;

    const tbody = $("#ld-table-body");
    if (!data.leads.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:#64748b;padding:1.5rem;">No prospect leads captured yet. Click Add Lead to create one.</td></tr>';
      return;
    }
    tbody.innerHTML = data.leads
      .map((l) => {
        const intCls = l.interest_level === "High" ? "badge-success" : l.interest_level === "Low" ? "badge-neutral" : "badge-info";
        const aiTag = l.interest_is_ai_estimated ? " (AI-Est.)" : "";
        return `
          <tr>
            <td><strong>${escapeHtml(l.name)}</strong><br><small class="muted-text">${escapeHtml(l.email || "-")}</small></td>
            <td>${escapeHtml(l.company)}</td>
            <td>${escapeHtml(l.designation || "-")}</td>
            <td>${escapeHtml(getProductName(l.product_id))}</td>
            <td>${l.question_count || 0}</td>
            <td><span class="badge ${intCls}">${escapeHtml(l.interest_level)}${aiTag}</span></td>
            <td><span class="badge badge-warning">${escapeHtml(l.follow_up_status)}</span></td>
            <td><button type="button" class="btn btn-secondary btn-sm btn-view-lead" data-id="${l.id}">View Details</button></td>
          </tr>
        `;
      })
      .join("");

    $$(".btn-view-lead").forEach((b) => b.addEventListener("click", () => openLeadDrawer(Number(b.dataset.id))));
  } catch (err) {
    showToast(`Failed to load leads: ${err.message}`, "error");
  }
}

$("#btn-open-add-lead").addEventListener("click", () => $("#modal-add-lead").classList.remove("hidden"));
$$("[data-close-modal]").forEach((b) =>
  b.addEventListener("click", () => $(`#${b.dataset.closeModal}`).classList.add("hidden"))
);

$("#form-add-lead").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await apiFetch("/api/leads", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: $("#new-lead-name").value.trim(),
        company: $("#new-lead-company").value.trim(),
        email: $("#new-lead-email").value.trim(),
        designation: $("#new-lead-role").value.trim(),
        product_id: $("#new-lead-product").value,
        follow_up_status: $("#new-lead-status").value,
        notes: $("#new-lead-notes").value.trim(),
      }),
    });
    $("#form-add-lead").reset();
    $("#modal-add-lead").classList.add("hidden");
    showToast("Lead captured successfully", "success");
    loadLeads();
    loadLeadsDropdown();
  } catch (err) {
    showToast(`Error creating lead: ${err.message}`, "error");
  }
});

$("#btn-close-drawer").addEventListener("click", () => $("#drawer-lead-detail").classList.add("hidden"));

async function openLeadDrawer(leadId) {
  try {
    const data = await apiFetch(`/api/leads/${leadId}`);
    const l = data.lead;
    $("#drawer-lead-name").textContent = l.name;
    $("#drawer-lead-sub").textContent = `${l.designation || "Prospect"} · ${l.company} · ${getProductName(l.product_id)}`;

    $("#drawer-lead-body").innerHTML = `
      <div class="info-tile">
        <strong>AI-Generated Sales Insight ${l.interest_is_ai_estimated ? "(AI-Estimated)" : "(Sales Reviewed)"}</strong>
        <p style="margin:0.35rem 0 0;font-size:0.83rem;">${escapeHtml(l.ai_insight || "No insight generated yet.")}</p>
      </div>

      <div class="form-row-2">
        <div class="form-group">
          <label>Interest Level</label>
          <select id="edit-lead-interest" class="form-select">
            <option value="High" ${l.interest_level === "High" ? "selected" : ""}>High</option>
            <option value="Medium" ${l.interest_level === "Medium" ? "selected" : ""}>Medium</option>
            <option value="Low" ${l.interest_level === "Low" ? "selected" : ""}>Low</option>
          </select>
        </div>
        <div class="form-group">
          <label>Follow-Up Status</label>
          <select id="edit-lead-status" class="form-select">
            <option value="New Lead" ${l.follow_up_status === "New Lead" ? "selected" : ""}>New Lead</option>
            <option value="Pending" ${l.follow_up_status === "Pending" ? "selected" : ""}>Pending</option>
            <option value="Contacted" ${l.follow_up_status === "Contacted" ? "selected" : ""}>Contacted</option>
            <option value="Qualified" ${l.follow_up_status === "Qualified" ? "selected" : ""}>Qualified</option>
          </select>
        </div>
      </div>

      <div class="form-group">
        <label>Follow-Up Notes</label>
        <textarea id="edit-lead-notes" class="form-textarea" rows="3">${escapeHtml(l.notes || "")}</textarea>
      </div>

      <div class="inline-controls">
        <button type="button" id="btn-save-lead-drawer" class="btn btn-primary">Save Changes</button>
        <button type="button" id="btn-delete-lead-drawer" class="btn btn-danger">Delete Lead</button>
      </div>

      <div>
        <h4 style="margin:0.5rem 0;">Questions Asked (${l.questions?.length || 0})</h4>
        ${
          l.questions?.length
            ? l.questions
                .map(
                  (q) => `<div class="info-tile" style="margin-bottom:0.45rem;"><strong>[${escapeHtml(q.detected_intent)}] ${escapeHtml(q.question)}</strong><small>${fmtDate(q.created_at)}</small></div>`
                )
                .join("")
            : '<p class="muted-text">No Q&A linked yet. Select this lead in Live AI Sales to track questions.</p>'
        }
      </div>
    `;

    $("#btn-save-lead-drawer").addEventListener("click", async () => {
      await apiFetch(`/api/leads/${l.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          interest_level: $("#edit-lead-interest").value,
          follow_up_status: $("#edit-lead-status").value,
          notes: $("#edit-lead-notes").value,
        }),
      });
      showToast("Lead updated", "success");
      loadLeads();
      openLeadDrawer(l.id);
    });

    $("#btn-delete-lead-drawer").addEventListener("click", async () => {
      if (!confirm(`Delete lead ${l.name}?`)) return;
      await apiFetch(`/api/leads/${l.id}`, { method: "DELETE" });
      $("#drawer-lead-detail").classList.add("hidden");
      showToast("Lead deleted");
      loadLeads();
      loadLeadsDropdown();
    });

    $("#drawer-lead-detail").classList.remove("hidden");
  } catch (err) {
    showToast(`Failed to open lead: ${err.message}`, "error");
  }
}

/* --------------------------------------------------------------------------
 * PAGE 5: KNOWLEDGE BASE & RAG EXPLORER
 * -------------------------------------------------------------------------- */
$$("[data-kb-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.kbTab;
    $$("[data-kb-tab]").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".kb-subtab").forEach((p) => p.classList.toggle("active", p.id === `kb-subtab-${t}`));
  });
});

$("#kb-product-select").addEventListener("change", loadKBPage);
$("#btn-kb-refresh").addEventListener("click", loadKBPage);

async function loadKBPage() {
  const productKey = $("#kb-product-select").value || state.config?.default_product || "pulsecrm_ai";
  try {
    const stats = await apiFetch(`/api/kb/stats?product_key=${encodeURIComponent(productKey)}`);
    $("#kb-kpi-docs").textContent = stats.documents;
    $("#kb-kpi-chunks").textContent = stats.chunks;
    $("#kb-kpi-mode").textContent = stats.embedding_mode;
    $("#rag-exp-mode").textContent = stats.embedding_mode;

    const docs = stats.documents_list || [];
    const tbody = $("#kb-docs-tbody");
    if (!docs.length) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#64748b;">No documents indexed for this product.</td></tr>';
      return;
    }
    tbody.innerHTML = docs
      .map((d) => {
        const stCls = d.status === "Indexed" ? "badge-success" : d.status === "Failed" ? "badge-danger" : "badge-warning";
        return `
          <tr>
            <td><strong>${escapeHtml(d.filename)}</strong><br><small class="muted-text">${(d.size_bytes / 1024).toFixed(1)} KB</small></td>
            <td>${escapeHtml(d.file_type.toUpperCase())}</td>
            <td>v${escapeHtml(d.version)}</td>
            <td>${d.chunk_count}</td>
            <td><span class="badge ${stCls}">${escapeHtml(d.status)}</span></td>
            <td>${fmtDate(d.updated_at)}</td>
            <td>
              <div class="inline-controls">
                <button type="button" class="btn btn-secondary btn-sm kb-view" data-id="${d.id}">View</button>
                <button type="button" class="btn btn-secondary btn-sm kb-reidx" data-id="${d.id}">Reindex</button>
                <button type="button" class="btn btn-danger btn-sm kb-del" data-id="${d.id}" data-name="${escapeHtml(d.filename)}">Delete</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    $$(".kb-view").forEach((b) => b.addEventListener("click", () => previewDocument(Number(b.dataset.id))));
    $$(".kb-reidx").forEach((b) =>
      b.addEventListener("click", async () => {
        b.disabled = true;
        b.textContent = "Indexing...";
        try {
          await apiFetch(`/api/kb/documents/${b.dataset.id}/reindex`, { method: "POST" });
          showToast("Document re-indexed", "success");
          loadKBPage();
        } catch (err) {
          showToast(`Reindex failed: ${err.message}`, "error");
        }
      })
    );
    $$(".kb-del").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!confirm(`Delete ${b.dataset.name} from Knowledge Base?`)) return;
        await apiFetch(`/api/kb/documents/${b.dataset.id}`, { method: "DELETE" });
        showToast("Document deleted");
        loadKBPage();
      })
    );
  } catch (err) {
    showToast(`Knowledge Base error: ${err.message}`, "error");
  }
}

async function previewDocument(docId) {
  try {
    const data = await apiFetch(`/api/kb/documents/${docId}/preview`);
    $("#doc-preview-title").textContent = `${data.document.filename} (v${data.document.version})`;
    $("#doc-preview-body").innerHTML = (data.chunks || [])
      .map(
        (c, i) => `
        <div class="evidence-card">
          <div class="evidence-head">
            <strong>Chunk #${i + 1} · ${escapeHtml(c.section)}</strong>
            <span class="badge badge-neutral">${c.page_number ? `Page ${c.page_number}` : "Doc"}</span>
          </div>
          <pre>${escapeHtml(c.text)}</pre>
        </div>`
      )
      .join("");
    $("#modal-doc-preview").classList.remove("hidden");
  } catch (err) {
    showToast(`Preview failed: ${err.message}`, "error");
  }
}

const dropzone = $("#kb-dropzone");
const kbInput = $("#kb-file-input");
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.length) uploadKBDocument(e.dataTransfer.files[0]);
});
kbInput.addEventListener("change", () => {
  if (kbInput.files?.length) {
    uploadKBDocument(kbInput.files[0]);
    kbInput.value = "";
  }
});

async function uploadKBDocument(file) {
  const form = new FormData();
  form.append("product_key", $("#kb-product-select").value);
  form.append("file", file);
  try {
    const res = await apiFetch("/api/kb/upload", { method: "POST", body: form });
    if (res.duplicate) {
      showToast(`Duplicate detected (SHA-256 matches ${res.filename} v${res.version}) — skipped.`, "info");
    } else {
      showToast(`Indexed ${res.filename} (v${res.version})`, "success");
    }
    loadKBPage();
  } catch (err) {
    showToast(`Upload rejected: ${err.message}`, "error");
  }
}

$("#form-kb-text").addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = $("#kb-text-content").value.trim();
  if (content.length < 10) {
    showToast("Please enter at least 10 characters of product details.", "error");
    return;
  }
  const btn = $("#btn-kb-upload-text");
  btn.disabled = true;
  btn.textContent = "Saving & Indexing...";
  try {
    const res = await apiFetch("/api/kb/upload-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#kb-product-select").value,
        title: $("#kb-text-title").value.trim() || "product_overview",
        content,
      }),
    });
    if (res.duplicate) {
      showToast(`Matching text already indexed as ${res.filename} (v${res.version})`, "info");
    } else {
      showToast(`Saved & indexed ${res.filename} (v${res.version})`, "success");
      $("#form-kb-text").reset();
    }
    loadKBPage();
  } catch (err) {
    showToast(`Failed to index text: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Save & Index Product Details";
  }
});

function openNewProductModal() {
  $("#modal-new-product").classList.remove("hidden");
  $("#new-prod-name").focus();
}

$("#btn-studio-new-product").addEventListener("click", openNewProductModal);
$("#btn-kb-new-product").addEventListener("click", openNewProductModal);

$("#form-new-product").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#btn-save-new-product");
  btn.disabled = true;
  btn.textContent = "Creating...";
  try {
    const res = await apiFetch("/api/products", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: $("#new-prod-name").value.trim(),
        industry: $("#new-prod-industry").value,
        tagline: $("#new-prod-tagline").value.trim(),
        default_topic: $("#new-prod-topic").value.trim(),
        initial_text: $("#new-prod-initial-text").value.trim(),
      }),
    });
    const newKey = res.product.product_key;
    state.config = await apiFetch("/api/config");
    populateAllSelects(newKey);
    $("#form-new-product").reset();
    $("#modal-new-product").classList.add("hidden");
    showToast(`Created workspace '${res.product.name}' and added to all dropdowns`, "success");
    await Promise.all([loadKBPage(), loadOverview()]);
  } catch (err) {
    showToast(`Create product failed: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Create Product Workspace";
  }
});

$("#rag-exp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#btn-rag-test");
  btn.disabled = true;
  btn.textContent = "Running Hybrid RAG...";
  try {
    const res = await apiFetch("/api/kb/rag-test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_key: $("#rag-exp-product").value,
        query: $("#rag-exp-query").value.trim(),
        top_k: 4,
      }),
    });
    $("#rag-exp-mode").textContent = res.embedding_mode;
    $("#rag-exp-answer-box").classList.remove("hidden");
    const verdict = $("#rag-exp-verdict");
    verdict.textContent = res.has_relevant_evidence && res.grounded ? "Evidence Verified" : "Abstained / Unverified";
    verdict.className = `badge ${res.has_relevant_evidence && res.grounded ? "badge-success" : "badge-warning"}`;
    $("#rag-exp-intent").textContent = `Intent: ${res.detected_intent}`;
    $("#rag-exp-llm-mode").textContent = `LLM: ${res.mode} · Best Score: ${res.best_score}`;
    $("#rag-exp-answer-text").textContent = res.answer;

    renderEvidenceCards("#rag-exp-chunks", res.results);
  } catch (err) {
    showToast(`RAG Explorer error: ${err.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Hybrid RAG";
  }
});

/* --------------------------------------------------------------------------
 * PAGE 6: ANALYTICS
 * -------------------------------------------------------------------------- */
async function loadAnalytics() {
  try {
    const data = await apiFetch("/api/analytics");
    const s = data.summary;
    $("#an-kpi-videos").textContent = s.videos_generated;
    $("#an-kpi-rate").textContent = `${s.render_success_rate}%`;
    $("#an-kpi-questions").textContent = s.total_questions;
    $("#an-kpi-latency").textContent = `${s.avg_qa_response_ms} ms`;
    $("#an-kpi-leads").textContent = s.active_leads;

    renderBarChart("#an-trend-chart", data.daily_video_trend);

    const intentWrap = $("#an-intent-bars");
    if (!data.intent_breakdown?.length) {
      intentWrap.innerHTML = '<div class="empty-box"><p>No buyer questions recorded yet.</p></div>';
    } else {
      const maxI = Math.max(1, ...data.intent_breakdown.map((i) => i.cnt));
      intentWrap.innerHTML = data.intent_breakdown
        .map(
          (i) => `
        <div class="kv-bar-row">
          <div class="kv-bar-top"><span>${escapeHtml(i.detected_intent)}</span><span>${i.cnt}</span></div>
          <div class="kv-bar-track"><div class="kv-bar-fill" style="width:${Math.round((i.cnt / maxI) * 100)}%"></div></div>
        </div>`
        )
        .join("");
    }

    const qBody = $("#an-top-questions");
    qBody.innerHTML = data.top_questions?.length
      ? data.top_questions
          .map(
            (q) => `<tr><td>${escapeHtml(q.question)}</td><td>${escapeHtml(getProductName(q.product_id))}</td><td><span class="badge badge-neutral">${escapeHtml(q.detected_intent)}</span></td><td>${q.ask_count}</td></tr>`
          )
          .join("")
      : '<tr><td colspan="4" style="text-align:center;color:#64748b;">No questions asked yet.</td></tr>';

    const jBody = $("#an-jobs-tbody");
    jBody.innerHTML = data.recent_jobs?.length
      ? data.recent_jobs
          .map((j) => {
            const cls = j.status === "completed" ? "badge-success" : j.status === "failed" ? "badge-danger" : "badge-info";
            const actionBtn =
              j.status === "failed"
                ? `<button type="button" class="btn btn-secondary btn-sm an-retry" data-id="${escapeHtml(j.job_id)}">Retry</button>`
                : j.download_url
                ? `<a href="${escapeHtml(j.download_url)}" class="link-action" download>MP4</a>`
                : "-";
            return `<tr><td>${escapeHtml(j.title)}</td><td>${escapeHtml(j.presentation_style)}</td><td><span class="badge ${cls}">${escapeHtml(j.status)}</span></td><td>${actionBtn}</td></tr>`;
          })
          .join("")
      : '<tr><td colspan="4" style="text-align:center;color:#64748b;">No render jobs recorded yet.</td></tr>';

    $$(".an-retry").forEach((b) =>
      b.addEventListener("click", async () => {
        await apiFetch(`/api/jobs/${b.dataset.id}/retry`, { method: "POST" });
        showToast("Retrying failed render job", "success");
        loadAnalytics();
      })
    );
  } catch (err) {
    showToast(`Analytics error: ${err.message}`, "error");
  }
}

/* --------------------------------------------------------------------------
 * PAGE 7: SETTINGS
 * -------------------------------------------------------------------------- */
$$("[data-set-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.setTab;
    $$("[data-set-tab]").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".set-tab").forEach((p) => p.classList.toggle("active", p.id === `set-tab-${t}`));
  });
});

async function loadSettingsPage() {
  try {
    const data = await apiFetch("/api/settings");
    const st = data.settings;
    $("#set-workspace-name").value = st.workspace_name || "";
    $("#set-company-brand").value = st.company_brand || "";
    $("#set-default-voice").value = st.default_voice || state.config.default_voice;
    $("#set-default-style").value = st.default_presentation_style || "ai_presenter";
    $("#set-llm-readonly").value = state.config.llm_model;
    $("#set-emb-readonly").value = state.config.embedding_model;

    $("#set-store-videos").textContent = `${data.storage.videos_mb} MB`;
    $("#set-store-docs").textContent = `${data.storage.documents_kb} KB`;
    $("#set-store-db").textContent = `${data.storage.database_kb} KB`;

    $("#set-products-list").innerHTML = state.config.products
      .map(
        (p) => `
      <div class="info-tile">
        <div class="label-action-row">
          <strong>${escapeHtml(p.name)}</strong>
          ${
            p.is_builtin
              ? '<span class="badge badge-neutral">Built-in</span>'
              : `<button type="button" class="btn btn-danger btn-sm set-del-prod" data-key="${escapeHtml(p.key)}" data-name="${escapeHtml(p.name)}">Delete</button>`
          }
        </div>
        <small>${escapeHtml(p.industry)}</small>
        <p style="margin:0.35rem 0 0;font-size:0.78rem;color:#475569;">${escapeHtml(p.tagline)}</p>
      </div>`
      )
      .join("");

    $$(".set-del-prod").forEach((b) =>
      b.addEventListener("click", async () => {
        if (!confirm(`Delete custom product '${b.dataset.name}' and its Knowledge Base documents?`)) return;
        try {
          await apiFetch(`/api/products/${encodeURIComponent(b.dataset.key)}`, { method: "DELETE" });
          state.config = await apiFetch("/api/config");
          populateAllSelects(state.config.default_product);
          loadSettingsPage();
          loadKBPage();
          showToast(`Deleted ${b.dataset.name}`);
        } catch (err) {
          showToast(`Delete failed: ${err.message}`, "error");
        }
      })
    );

    const sec = data.security;
    const checks = [
      ["Gemini Key Configured (.env)", sec.gemini_key_configured ? "Configured on server" : "Offline fallback"],
      ["Frontend Secret Exposure", sec.keys_exposed_to_frontend ? "Exposed" : "Protected (Never exposed)"],
      ["Product KB Isolation", sec.product_isolation ? "Enforced per product_id" : "Disabled"],
      ["Prompt Injection Delimiters", sec.prompt_injection_delimiters ? "Enabled (<retrieved_evidence>)" : "Disabled"],
      ["Upload File Validation", `${sec.allowed_upload_types.join(", ")} · max ${sec.upload_size_limit_mb} MB`],
    ];
    $("#set-security-list").innerHTML = checks
      .map(([title, val]) => `<div class="info-tile"><strong>${escapeHtml(title)}</strong><small>${escapeHtml(val)}</small></div>`)
      .join("");
  } catch (err) {
    showToast(`Settings load error: ${err.message}`, "error");
  }
}

$("#btn-save-settings-gen").addEventListener("click", async () => {
  await saveSettings({
    workspace_name: $("#set-workspace-name").value.trim(),
    company_brand: $("#set-company-brand").value.trim(),
  });
});

$("#btn-save-settings-ai").addEventListener("click", async () => {
  await saveSettings({
    default_voice: $("#set-default-voice").value,
    default_presentation_style: $("#set-default-style").value,
  });
});

async function saveSettings(payload) {
  try {
    const res = await apiFetch("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.settings.workspace_name) $("#header-workspace-badge").textContent = res.settings.workspace_name;
    showToast("Settings saved", "success");
  } catch (err) {
    showToast(`Save failed: ${err.message}`, "error");
  }
}

initApp();
