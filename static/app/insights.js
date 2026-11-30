/* Renderers for the report's overview, citation explorer, fact verification, analysis dashboard and the
   sections derived from analysis and conflicts. Pure functions: report data in, HTML out. report.js owns
   the state and the events. */
(() => {
  const STATUS = {
    supported: { cls: "ok", text: "Supported" },
    partial: { cls: "warn", text: "Partially supported" },
    contradicted: { cls: "bad", text: "Contradicted" },
    unverified: { cls: "", text: "Unverified" },
  };
  const VERDICT = { supports: "ok", partly: "warn", contradicts: "bad" };
  const KIND = { finding: "Finding", trend: "Trend", consensus: "Consensus", change: "Change over time", disagreement: "Disagreement" };
  const TONES = ["positive", "neutral", "negative"];

  // Where a score from -1 to +1 sits on a 0-100% axis, and a bar from the zero line to it.
  function axis(value) {
    return (Math.max(-1, Math.min(1, Number(value) || 0)) + 1) * 50;
  }
  function zeroBar(score, tone) {
    const at = axis(score);
    return `<b class="${tone}" style="left:${Math.min(50, at)}%;width:${Math.abs(at - 50)}%"></b>`;
  }
  function signed(score) {
    const value = Number(score) || 0;
    return (value > 0 ? "+" : value < 0 ? "\u2212" : "") + Math.abs(value).toFixed(2);
  }

  function titles(report) {
    return Object.fromEntries(report.outline.map((item, i) => [item.id, `${i + 1}. ${item.title}`]));
  }

  // claim key "section:index" -> verification result, only while the sentence still reads the same
  function verdicts(report) {
    const out = {};
    const v = report.verification;
    if (!v) return out;
    for (const r of v.results) {
      const claim = report.sections[r.section_id]?.claims[r.claim_index];
      if (claim && claim.text === r.text) out[`${r.section_id}:${r.claim_index}`] = r;
    }
    return out;
  }

  function sourceLink(report, sid, h) {
    const source = report.sources[sid];
    const n = report.numbers[sid];
    if (!source) return "";
    return `${n ? `<a class="cite" href="#ref-${n}" data-ref aria-label="Reference ${n}">${h.citeLabel(n)}</a>` : ""}<span class="pill">${h.esc(source.domain)}</span>`;
  }

  function dates(source) {
    return [source.published ? `published ${source.published}` : "no publish date",
      source.fetched_at ? `retrieved ${source.fetched_at.slice(0, 10)}` : ""].filter(Boolean).join(" · ");
  }

  // ------------------------------------------------------------------------------------------ overview
  function overview(report, h) {
    const sections = report.outline.filter((i) => report.sections[i.id]?.text);
    const publishers = new Set(Object.keys(report.numbers).map((sid) => report.sources[sid].domain.replace(/^www\./, "")));
    const post = report.post || {};
    const steps = { verifying: "Checking every claim against the sources", analysing: "Analysing sentiment, risks and opportunities" };
    const progress = ["planning", "researching", "revising"].includes(report.status)
      ? `<p class="ov-progress live">${h.esc(report.status === "planning" ? "Planning the outline" : "Researching and writing")}…</p>`
      : post.state === "running" ? `<p class="ov-progress live">${steps[post.step] || "Finishing"}…</p>`
      : post.state === "failed" ? `<p class="ov-progress bad">Finishing steps failed: ${h.esc(post.error || "")}</p>` : "";
    const v = report.verification;
    const chips = v ? Object.entries(v.summary).map(([name, n]) =>
      `<button type="button" class="pill ${STATUS[name].cls} ov-chip" data-go-verify="${name}">${n} ${name}</button>`).join("") : "";
    const summary = report.sections["synth-summary"]?.text || "";
    const snippet = summary ? summary.split(/(?<=[.!?])\s+/).slice(0, 2).join(" ") : "";
    const a = report.analysis;
    const conflicts = report.conflicts?.enabled ? report.conflicts.summary.total : null;
    return `<div class="ov">
      ${progress}
      <div class="ov-stats">
        <div><b>${sections.length}</b><span>sections</span></div>
        <div><b>${Object.keys(report.numbers).length}</b><span>sources</span></div>
        <div><b>${publishers.size}</b><span>publishers</span></div>
        <div><b>${report.trust ? Math.round(report.trust * 100) + "%" : "–"}</b><span>trust</span></div>
      </div>
      ${snippet ? `<p class="ov-summary">${h.esc(snippet)}</p>` : ""}
      ${v ? `<div class="ov-row"><span class="ov-label">Claims</span>${chips}${v.stale ? '<span class="pill warn">out of date</span>' : ""}</div>` : ""}
      ${a ? `<div class="ov-row"><span class="ov-label">Tone</span><span class="pill ${h.toneClass(a.overall.label)}">${a.overall.label}</span>
        <span class="hint">${(a.opportunities || []).length} opportunities · ${(a.risks || []).length} risks · ${(a.recommendations || a.next_steps || []).length} recommendations</span></div>` : ""}
      ${conflicts !== null ? `<div class="ov-row"><span class="ov-label">Conflicts</span><span class="pill ${conflicts ? "warn" : "ok"}">${conflicts}</span></div>` : ""}
      ${report.status === "ready" && !report.has_synthesis ? '<button type="button" class="btn small" data-add-synthesis>Add summary &amp; conclusion</button>' : ""}
    </div>`;
  }

  // ------------------------------------------------------------------------------------------ citation explorer
  function sourceExplorer(report, ui, h) {
    const ids = Object.keys(report.numbers);
    if (!ids.length) return '<p class="hint">Sources appear here once sections are written. Only pages that were actually fetched can be cited.</p>';
    const tone = report.analysis ? report.analysis.sources : {};
    const t = titles(report);
    return `<p class="hint" style="margin-bottom:10px">Every page the report cites, with the passages it was checked against and the sentences that cite it.</p>` + ids.map((sid) => {
      const source = report.sources[sid];
      const passages = [];
      const citing = [];
      for (const item of report.outline) {
        const section = report.sections[item.id];
        if (!section) continue;
        for (const p of section.evidence || []) if (p.source_id === sid && !passages.includes(p.text)) passages.push(p.text);
        section.claims.forEach((claim, i) => { if (claim.source_ids.includes(sid)) citing.push({ sec: item.id, i, text: claim.text }); });
      }
      const open = ui.openSource === sid;
      return `<div class="card src-card" data-source="${sid}">
        <a class="card-title" href="${h.esc(source.url)}" target="_blank" rel="noopener noreferrer">${h.citeLabel(report.numbers[sid])} ${h.esc(h.plainTitle(source.title))}</a>
        <div class="card-row"><span class="pill">${h.esc(source.domain)}</span><span class="pill">trust ${Math.round(source.trust * 100)}%</span>
          ${tone[sid] ? `<span class="pill ${h.toneClass(tone[sid].label)}">${tone[sid].label}</span>` : ""}</div>
        <div class="card-row">${h.esc(dates(source))}</div>
        <details class="src-more" ${open ? "open" : ""} data-src-details="${sid}">
          <summary>${citing.length} citing sentence${citing.length === 1 ? "" : "s"} · ${passages.length} evidence passage${passages.length === 1 ? "" : "s"}</summary>
          <div class="src-cites">${citing.map((c) => `<a class="src-cite" href="#cl-${c.sec}-${c.i}" data-claim-link="${c.sec}:${c.i}"><small>${h.esc(t[c.sec] || "")}</small>${h.esc(c.text)}</a>`).join("")}</div>
          ${passages.map((p) => `<blockquote class="q">${h.esc(p)}</blockquote>`).join("")}
        </details></div>`;
    }).join("");
  }

  // ------------------------------------------------------------------------------------------ fact verification
  function verify(report, ui, h) {
    if (report.status !== "ready" && !report.verification) return '<p class="hint">Claims can be checked once the report is ready.</p>';
    const v = report.verification;
    const running = ui.verifying || report.post?.step === "verifying" && report.post?.state === "running";
    const head = `<div class="vf-head">
        <button type="button" class="btn small ${v ? "" : "primary"}" data-verify ${running || report.status !== "ready" ? "disabled" : ""}>${running ? "Checking…" : v ? "Re-check" : "Check all claims"}</button>
        <span class="cf-status" aria-live="polite">${v ? `Last checked: ${h.when(v.checked_at)}` : "Not checked yet"}</span></div>
      <p class="hint vf-intro">Each sentence is compared with passages from every source in this report, not only the ones it cites. Pages from the same publisher, or copies of the same text, count as one origin.</p>`;
    if (!v) return head + (ui.error ? `<p class="notice bad cf-note">${h.esc(ui.error)}</p>` : "");
    const t = titles(report);
    const conflictOf = {};
    for (const item of report.conflicts?.enabled ? report.conflicts.items : []) {
      for (const side of item.positions) for (const ref of side.sentences) conflictOf[`${ref.section_id}:${ref.claim_index}`] = item;
    }
    const filter = ui.verifyFilter || "all";
    const filters = ["all", "supported", "partial", "contradicted", "unverified"].map((name) => {
      const n = name === "all" ? v.results.length : v.summary[name];
      return `<button type="button" class="seg-chip ${filter === name ? "on" : ""}" data-verify-filter="${name}" aria-pressed="${filter === name}">${name === "all" ? "All" : STATUS[name].text} <b>${n}</b></button>`;
    }).join("");
    const order = { contradicted: 0, partial: 1, unverified: 2, supported: 3 };
    const rows = v.results.filter((r) => filter === "all" || r.status === filter)
      .sort((a, b) => order[a.status] - order[b.status]);
    const card = (r) => {
      const s = STATUS[r.status];
      const conflict = conflictOf[`${r.section_id}:${r.claim_index}`];
      const side = (list) => list.map((e) => `<div class="vf-ev"><div class="card-row">${sourceLink(report, e.source_id, h)}<span class="pill ${VERDICT[e.verdict] || ""}">${e.verdict}</span>${e.checks_disagree ? '<span class="pill warn" title="The write-time check accepted this source for the sentence, this check did not: read it yourself">checks disagree</span>' : ""}</div>
          <blockquote class="q">${h.esc(e.excerpt)}</blockquote></div>`).join("");
      const backing = r.evidence.filter((e) => e.verdict !== "contradicts");
      const against = r.evidence.filter((e) => e.verdict === "contradicts");
      return `<div class="card vf-card">
        <div class="card-row" style="margin-top:0"><span class="pill ${s.cls}">${s.text}</span>
          ${r.origins ? `<span class="hint">${r.origins} independent origin${r.origins > 1 ? "s" : ""}</span>` : ""}
          ${r.repeated ? '<span class="pill warn" title="Several pages repeat the same original source: they are not independent confirmation">repeated, not independent</span>' : ""}</div>
        <a class="vf-claim" href="#cl-${r.section_id}-${r.claim_index}" data-claim-link="${r.section_id}:${r.claim_index}"><small>${h.esc(t[r.section_id] || "")}</small>${h.esc(r.text)}</a>
        ${against.length && backing.length ? `<div class="vf-split"><div><span class="hint">Backing</span>${side(backing)}</div><div><span class="hint">Contradicting</span>${side(against)}</div></div>`
          : against.length ? `<div class="vf-against"><span class="hint">Contradicting evidence (nothing in the report backs this sentence)</span>${side(against)}</div>`
          : r.evidence.length ? `<details class="vf-more"><summary>Evidence (${r.evidence.length})</summary>${side(r.evidence)}</details>`
          : '<p class="hint">No passage in the report\'s sources states this.</p>'}
        ${conflict ? `<button type="button" class="linkish" data-open-conflict="${conflict.conflict_id}">See conflict ${conflict.label}</button>` : ""}
      </div>`;
    };
    return `${head}
      ${v.stale ? '<p class="notice cf-note">The report changed after this check. Re-check to update it.</p>' : ""}
      ${ui.error ? `<p class="notice bad cf-note">${h.esc(ui.error)}</p>` : ""}
      <div class="seg-chips" role="group" aria-label="Filter by status">${filters}</div>
      <div class="vf-list">${rows.length ? rows.map(card).join("") : '<p class="hint">No claims with this status.</p>'}</div>`;
  }

  // ------------------------------------------------------------------------------------------ analysis dashboard
  function evidenceList(report, item, h) {
    if (!(item.evidence || []).length) return "";
    return `<details class="vf-more"><summary>Evidence (${item.evidence.length})</summary>${item.evidence.map((e) =>
      `<a class="src-cite" href="#cl-${e.section_id}-${e.claim_index}" data-claim-link="${e.section_id}:${e.claim_index}">${h.esc(e.text)} ${(e.sources || []).map((n) => h.citeLabel(n)).join("")}</a>`).join("")}</details>`;
  }

  function insightCard(report, item, extra, h) {
    const t = titles(report);
    const conf = item.confidence ? `<span class="pill ${item.confidence === "high" ? "ok" : item.confidence === "low" ? "warn" : ""}" title="${item.origins || 0} independent publisher(s)${item.disputed ? ", and a claim behind it is contradicted" : ""}">${item.confidence} confidence</span>` : "";
    return `<div class="insight">
      <div class="ins-head">${item.kind ? `<span class="pill">${KIND[item.kind] || item.kind}</span>` : ""}${conf}</div>
      <div class="ins-text">${h.esc(item.text)}</div>
      ${extra}
      <div class="card-row">${item.sections.map((sid) => `<a class="pill cf-sec" href="#sec-${sid}">${h.esc(t[sid] || sid)}</a>`).join("")}
        ${item.sources.map((n) => `<a class="cite" href="#ref-${n}" data-ref>${h.citeLabel(n)}</a>`).join("")}</div>
      ${evidenceList(report, item, h)}</div>`;
  }

  function analysis(report, ui, h) {
    const a = report.analysis;
    const running = ui.analysing || report.post?.step === "analysing" && report.post?.state === "running";
    if (report.status !== "ready" && !a) return '<p class="hint">Analysis is available once the report is ready.</p>';
    if (!a) {
      return `<p class="hint" style="margin-bottom:12px">Sentiment across the sources, key insights, opportunities, risks and recommendations. Every point links back to the report sentences and sources it comes from.</p>
        <button class="btn primary" data-analyse ${running ? "disabled" : ""}>${running ? "Analysing…" : "Run analysis"}</button>`;
    }
    const t = titles(report);
    const names = Object.fromEntries(report.outline.map((item) => [item.id, item.title]));
    const order = Object.fromEntries(report.outline.map((item, i) => [item.id, i + 1]));
    const overall = a.overall;
    const rows = a.sections || [];
    const tones = Object.entries(a.sources || {}).filter(([sid]) => report.sources[sid]);
    const tally = (list, label) => list.filter((row) => row.label === label).length;
    const sourceTones = tones.map(([, tone]) => tone);
    const agree = rows.filter((row) => row.agrees).length;

    // Summary: three figures, then the reason in words.
    const stat = (name, figure, note, tone = "") => `<div class="an-stat">
        <span class="an-stat-name">${name}</span>
        <span class="an-fig">${figure}</span>
        <span class="an-stat-note ${tone}">${note}</span></div>`;
    const summary = `<div class="an-card an-summary">
        <div class="an-stats">
          ${stat("Overall", signed(overall.score), overall.label, h.toneClass(overall.label))}
          ${stat("Sections", `${tally(rows, "positive")}<small> of ${rows.length}</small>`, "positive")}
          ${tones.length ? stat("Sources", `${tally(sourceTones, "positive")}<small> of ${tones.length}</small>`, "positive") : ""}
        </div>
        <p class="an-why">${h.esc(overall.why)}</p>
      </div>`;

    // One diverging bar per section, the word-list score as a tick, the overall score as a dashed line.
    const chartRows = rows.map((row) => {
      const tick = row.lexicon_score === undefined ? ""
        : `<u style="left:${axis(row.lexicon_score)}%" title="Word-list score ${signed(row.lexicon_score)}"></u>`;
      return `<a class="ch-row" href="#sec-${row.id}" title="${h.esc(t[row.id] || row.id)}: ${signed(row.score)}">
          <span class="ch-n">${order[row.id] ?? ""}</span>
          <span class="ch-plot">${zeroBar(row.score, h.toneClass(row.label))}${tick}<s style="left:${axis(overall.score)}%"></s></span>
          <span class="ch-v">${signed(row.score)}</span></a>`;
    }).join("");
    const chart = `<div class="chart" role="img" aria-label="Sentiment score of each section, from -1 to +1">
        ${chartRows}
        <div class="ch-axis"><span></span><span class="ch-ticks"><i style="left:0">−1</i><i style="left:25%">−0.5</i><i style="left:50%">0</i><i style="left:75%">+0.5</i><i style="left:100%">+1</i></span><span></span></div>
      </div>
      <p class="an-legend"><span><i></i>LLM score</span><span><u></u>Word-list score</span><span><s></s>Overall</span></p>`;
    const notes = rows.map((row) => `<li class="an-row">
        <a class="an-title" href="#sec-${row.id}"><span class="an-n">${order[row.id] ?? ""}</span>${h.esc(names[row.id] || row.id)}</a>
        <p class="an-why">${h.esc(row.why)}</p>
        ${row.agrees === false ? '<p class="an-warn">The word-list score points the other way. Read this section yourself</p>' : ""}
      </li>`).join("");

    // Sources: the share of each tone, the least positive ones, then every source with the sentence behind its tone.
    const shares = [["positive", "ok"], ["neutral", ""], ["negative", "bad"]]
      .map(([label, tone]) => [label, tone, tally(sourceTones, label)]).filter(([, , n]) => n);
    const critical = [...tones].sort((x, y) => x[1].score - y[1].score).slice(0, 3).map(([sid, tone]) => {
      const source = report.sources[sid];
      return `<li class="sl-row">
          <span class="sl-n">${report.numbers[sid] ?? ""}</span>
          <a class="sl-title" href="${h.esc(source.url)}" target="_blank" rel="noopener noreferrer" title="${h.esc(h.plainTitle(source.title))}">${h.esc(h.plainTitle(source.title))}</a>
          <span class="sl-v">${signed(tone.score)}</span>
          <span class="sl-d">${h.esc(source.domain)}</span>
          <span class="sl-bar">${zeroBar(tone.score, h.toneClass(tone.label))}</span></li>`;
    }).join("");
    const filter = ui.toneFilter || "all";
    const chips = ["all", ...TONES].map((name) => `<button type="button" class="seg-chip ${filter === name ? "on" : ""}" data-tone-filter="${name}" aria-pressed="${filter === name}">${name === "all" ? "All" : name} <b>${name === "all" ? tones.length : tally(sourceTones, name)}</b></button>`).join("");
    const sourceRows = tones.filter(([, s]) => filter === "all" || s.label === filter).map(([sid, s]) => `<div class="tone-row">
        <div class="card-row" style="margin-top:0">${sourceLink(report, sid, h)}<span class="pill ${h.toneClass(s.label)}">${s.label} ${signed(s.score)}</span></div>
        ${s.evidence ? `<blockquote class="q">${h.esc(s.evidence)}</blockquote>` : ""}</div>`).join("") || '<p class="hint">No source with this tone.</p>';
    const sourceBlock = tones.length ? `
      <h3>Tone across ${tones.length} sources</h3>
      <div class="an-card an-pad">
        <div class="share" role="img" aria-label="${shares.map(([l, , n]) => `${n} ${l}`).join(", ")}">${shares.map(([label, tone, n]) => `<b class="${tone}" style="flex:${n}" title="${n} ${label}"></b>`).join("")}</div>
        <p class="an-legend share-legend">${shares.map(([label, tone, n]) => `<span><i class="${tone}"></i><em>${n}</em> ${label}</span>`).join("")}</p>
        <p class="sl-head">Least positive, worth reading for the other side</p>
        <ul class="sl">${critical}</ul>
        <p class="sl-head">Each source, with the sentence behind its tone</p>
        <div class="seg-chips" role="group" aria-label="Filter sources by sentiment">${chips}</div>
        ${sourceRows}
      </div>` : "";

    const group = (title, items, extra, cls) => !items || !items.length ? "" : `<h3 class="dot ${cls}">${title}</h3>` + items.map((item) => insightCard(report, item, extra(item), h)).join("");
    const disagreements = report.conflicts?.enabled ? report.conflicts.items.filter((i) => !i.dismissed) : [];
    return `${a.stale || report.analysis_stale ? `<p class="notice" style="margin:0 0 16px">The report changed after this analysis. <button class="btn small" data-analyse ${running ? "disabled" : ""}>${running ? "Analysing…" : "Run again"}</button></p>` : ""}
      <p class="hint" style="margin-bottom:8px">Sentiment is how the sources talk about the topic, from their own words. A tone, not a fact.</p>
      <h3>Overall sentiment</h3>
      ${summary}
      ${rows.length ? `<h3>Tone by section</h3>
      <div class="an-card an-pad">
        ${chart}
        <p class="an-note">The word-list check agrees with the LLM on ${agree} of ${rows.length} sections</p>
        <ul class="an-notes">${notes}</ul>
      </div>` : ""}
      ${sourceBlock}
      ${group("Key insights", a.takeaways, () => "", "")}
      ${disagreements.length ? `<h3 class="dot bad">Where sources disagree</h3>${disagreements.map((i) => `<div class="insight"><div class="ins-text">${h.esc(i.topic)}</div>
          <div class="card-row"><span class="pill">${i.resolution}</span><button type="button" class="linkish" data-open-conflict="${i.conflict_id}">Open ${i.label}</button></div></div>`).join("")}` : ""}
      ${group("Opportunities", a.opportunities, (i) => i.detail ? `<p class="ins-detail"><b>Potential benefit:</b> ${h.esc(i.detail)}</p>` : "", "ok")}
      ${group("Risks", a.risks, (i) => i.detail ? `<p class="ins-detail"><b>Potential impact:</b> ${h.esc(i.detail)}</p>` : "", "bad")}
      ${recommendations(report, h)}`;
  }

  function recommendations(report, h) {
    const a = report.analysis;
    const items = a ? (a.recommendations && a.recommendations.length ? a.recommendations : a.next_steps || []) : [];
    if (!items.length) return "";
    return `<h3 class="dot next">Recommendations</h3>` + items.map((item) => insightCard(report, item, [
      item.why ? `<p class="ins-detail"><b>Why:</b> ${h.esc(item.why)}</p>` : "",
      item.detail ? `<p class="ins-detail"><b>Expected benefit:</b> ${h.esc(item.detail)}</p>` : "",
      item.limits ? `<p class="ins-detail"><b>Limitations:</b> ${h.esc(item.limits)}</p>` : "",
    ].join(""), h)).join("");
  }

  // ------------------------------------------------------------------------------------------ sections derived from data
  function derivedSections(report, h) {
    const out = [];
    const cite = (sid) => report.numbers[sid] ? `<a class="cite" href="#ref-${report.numbers[sid]}" data-ref>${h.citeLabel(report.numbers[sid])}</a>` : "";
    const marks = (ns) => (ns || []).map((n) => `<a class="cite" href="#ref-${n}" data-ref>${h.citeLabel(n)}</a>`).join("");
    const live = report.conflicts?.enabled ? report.conflicts.items.filter((i) => !i.dismissed) : [];
    if (live.length) {
      out.push({ id: "conflicting", title: "Conflicting Information", body: `<ul class="derived">${live.map((item) => `<li>
        <b>${h.esc(item.topic)}</b> <span class="pill">${item.resolution}</span>
        ${item.positions.map((p) => `${h.esc(p.domain)}: ${h.esc(p.value || "see quote")} ${cite(p.source_id)}`).join("; ")}.
        <span class="derived-why">${h.esc(item.rationale)}</span>
        <button type="button" class="linkish" data-open-conflict="${item.conflict_id}">Compare ${item.label}</button></li>`).join("")}</ul>` });
    }
    const a = report.analysis;
    if (a && ((a.opportunities || []).length || (a.risks || []).length)) {
      const row = (label, item, field) => `<li><b>${label}:</b> ${h.esc(item.text)}${item.detail ? ` <span class="derived-why">${field}: ${h.esc(item.detail)}</span>` : ""} ${marks(item.sources)}</li>`;
      out.push({ id: "opps-risks", title: "Opportunities and Risks", body: `<ul class="derived">${(a.opportunities || []).map((i) => row("Opportunity", i, "Benefit")).join("")}${(a.risks || []).map((i) => row("Risk", i, "Impact")).join("")}</ul>` });
    }
    const recs = a ? (a.recommendations && a.recommendations.length ? a.recommendations : a.next_steps || []) : [];
    if (recs.length) {
      out.push({ id: "recommendations", title: "Recommendations", body: `<ol class="derived">${recs.map((item) => `<li><b>${h.esc(item.text)}</b> ${marks(item.sources)}
        ${item.why ? `<span class="derived-why">Why: ${h.esc(item.why)}</span>` : ""}
        ${item.detail ? `<span class="derived-why">Expected benefit: ${h.esc(item.detail)}</span>` : ""}
        ${item.limits ? `<span class="derived-why">Limitations: ${h.esc(item.limits)}</span>` : ""}</li>`).join("")}</ol>` });
    }
    return out;
  }

  // ------------------------------------------------------------------------------------------ conflicts side by side
  function compare(report, item, h) {
    return `<h2>${h.esc(item.label)} · ${h.esc(item.topic)}</h2>
      <div class="cmp-meta"><span class="pill">${item.type}</span><span class="pill">${item.resolution}</span><span class="hint">${item.confidence} confidence</span></div>
      <div class="cmp-grid" style="grid-template-columns: repeat(${Math.min(item.positions.length, 3)}, minmax(0, 1fr))">${item.positions.map((p) => `<div class="cf-side ${item.winning_claim_id === p.claim_id ? "win" : ""}">
        <div class="cf-side-head">${sourceLink(report, p.source_id, h)}${item.winning_claim_id === p.claim_id ? '<span class="pill ok">Preferred</span>' : ""}</div>
        <a class="cf-src" href="${h.esc(p.url)}" target="_blank" rel="noopener noreferrer">${h.esc(h.plainTitle(p.title) || p.domain)}</a>
        <div class="cf-value" style="margin-top:6px">${h.esc([p.value, p.period].filter(Boolean).join(" · "))}</div>
        <blockquote class="q">“${h.esc(p.quote)}”</blockquote>
        <p class="hint">${h.esc(p.trust.kind)} · trust ${p.trust.total.toFixed(2)}${p.trust.published ? ` · published ${h.esc(p.trust.published)}` : ""}</p>
        ${p.sentences.map((s) => `<a class="src-cite" href="#cl-${s.section_id}-${s.claim_index}" data-claim-link="${s.section_id}:${s.claim_index}">${h.esc(s.text)}</a>`).join("")}
      </div>`).join("")}</div>
      <p class="cf-why">${h.esc(item.rationale)}</p>
      <div class="dialog-actions"><button type="button" class="btn" data-close>Close</button></div>`;
  }

  window.Insights = { STATUS, verdicts, overview, sourceExplorer, verify, analysis, recommendations, derivedSections, compare, dates };
})();
