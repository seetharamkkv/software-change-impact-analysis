const vscode = require("vscode");
const http = require("http");
const https = require("https");
const path = require("path");
const { URL } = require("url");

function postJson(urlStr, body, { token, timeoutMs = 60000 } = {}) {
  return new Promise((resolve, reject) => {
    const url = new URL(urlStr);
    const lib = url.protocol === "https:" ? https : http;
    const data = Buffer.from(JSON.stringify(body), "utf8");
    const headers = {
      "Content-Type": "application/json",
      "Content-Length": data.length,
    };
    if (token) headers.Authorization = `Bearer ${token}`;
    const req = lib.request(
      {
        hostname: url.hostname,
        port: url.port || (url.protocol === "https:" ? 443 : 80),
        path: url.pathname,
        method: "POST",
        headers,
      },
      (res) => {
        let raw = "";
        res.on("data", (c) => (raw += c));
        res.on("end", () => {
          if (res.statusCode && res.statusCode >= 400) {
            reject(new Error(`HTTP ${res.statusCode}: ${raw}`));
            return;
          }
          try {
            resolve(JSON.parse(raw));
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error(`SCIA request timed out after ${timeoutMs}ms`));
    });
    req.on("error", reject);
    req.write(data);
    req.end();
  });
}

function escapeMdCell(s) {
  return String(s || "").replace(/\|/g, "\\|").replace(/`/g, "'");
}

// entity_id is path::kind::qualname
function shortName(candidateId) {
  if (!candidateId) return "?";
  const parts = String(candidateId).split("::");
  if (parts.length >= 3) return parts[parts.length - 1];
  return candidateId;
}

function fileOf(candidateId) {
  if (!candidateId) return "";
  return String(candidateId).split("::")[0] || "";
}

function pct(p) {
  return `${Math.round(Number(p) * 100)}%`;
}

function humanEvidence(items) {
  const retrieved = (items || []).filter((e) => e.source === "retrieved");
  const abstain = (items || []).find((e) => e.type === "abstain_reason");
  const attrs = (items || []).filter((e) => e.type === "feature_attribution");
  const lines = [];

  for (const e of retrieved) {
    const d = e.detail || {};
    if (e.type === "structural_path") {
      const hops = d.hops;
      if (hops === 0) {
        lines.push("- Graph: same entity as the change");
      } else {
        lines.push(`- Graph: ${hops} hop${hops === 1 ? "" : "s"} from the change`);
      }
    } else if (e.type === "historical_cochange") {
      let s = `- History: co-changed in ${d.count} prior commit(s)`;
      if (d.cond != null) s += ` (rate ${Number(d.cond).toFixed(2)})`;
      if (d.recency_days != null && d.recency_days < 3650) {
        s += `, ~${Number(d.recency_days).toFixed(1)} days ago`;
      }
      lines.push(s);
    } else if (e.type === "test_link") {
      if (d.is_test) lines.push("- Candidate is a test");
      if (d.tests_edge_to_seed) lines.push("- Direct tests edge to the changed code");
      else if (d.n_tests_edges > 0) lines.push(`- ${d.n_tests_edges} test edge(s) in the index`);
    } else if (e.type === "change_similarity") {
      const bits = [];
      if (d.same_path || d.in_changed_paths) bits.push("same changed file");
      if (d.name_overlap) bits.push("name overlap");
      lines.push(`- Similarity: ${bits.join(", ") || "related path"}`);
    } else {
      lines.push(`- ${e.type}`);
    }
  }

  if (attrs.length) {
    const top = attrs
      .slice()
      .sort((a, b) => (b.weight || 0) - (a.weight || 0))
      .slice(0, 3)
      .map((a) => a.detail?.feature)
      .filter(Boolean);
    if (top.length) lines.push(`- Top features: \`${top.join("`, `")}\``);
  }

  if (abstain?.detail?.codes?.length) {
    lines.push(
      `- Abstained (${abstain.detail.codes.join(", ")}): thin history or low confidence`
    );
  }

  return lines.length ? lines.join("\n") : "- No evidence";
}

function summaryTable(title, preds) {
  const lines = [
    `### ${title}`,
    "",
    "| Rank | Score | Status | Candidate | File |",
    "| ---: | ---: | --- | --- | --- |",
  ];
  preds.forEach((p, i) => {
    lines.push(
      `| ${i + 1} | ${pct(p.p_hat)} | ${p.abstain ? "abstain" : "ok"} | \`${escapeMdCell(
        shortName(p.candidate_id)
      )}\` | \`${escapeMdCell(fileOf(p.candidate_id))}\` |`
    );
  });
  lines.push("");
  return lines.join("\n");
}

function detailSection(title, preds) {
  const lines = [`### Why (${title})`, ""];
  for (const p of preds) {
    const status = p.abstain ? ", abstain" : "";
    lines.push(`#### ${shortName(p.candidate_id)} (${pct(p.p_hat)}${status})`);
    lines.push("");
    lines.push(humanEvidence(p.evidence));
    lines.push("");
  }
  return lines.join("\n");
}

function renderReport(result) {
  const t3 = result.bundles?.T3?.predictions || [];
  const t4 = result.bundles?.T4?.predictions || [];
  const nAbstain = [...t3, ...t4].filter((p) => p.abstain).length;
  const total = t3.length + t4.length;

  return [
    `# SCIA change impact`,
    "",
    `**Changed:** \`${(result.changed_paths || []).join(", ") || "?"}\``,
    "",
    `| | |`,
    `| --- | --- |`,
    `| Repo | \`${result.repo_path}\` |`,
    `| Model | \`${result.model_name}\` |`,
    `| Index gen | ${result.index_generation} |`,
    `| Frontier | ${result.frontier_size} |`,
    `| Time | ${Number(result.elapsed_s).toFixed(2)}s |`,
    `| Abstained | ${nAbstain} / ${total} |`,
    "",
    `## Ranked results`,
    "",
    summaryTable("T3 tests", t3),
    summaryTable("T4 components", t4),
    `## Evidence`,
    "",
    detailSection("tests", t3),
    detailSection("components", t4),
    `_Evidence is structured facts from the index. Abstain means do not overtrust the score._`,
    "",
  ].join("\n");
}

async function pickChangedPath(folder) {
  const active = vscode.window.activeTextEditor?.document;
  if (active && !active.isUntitled && active.fileName.endsWith(".py")) {
    const rel = path.relative(folder.uri.fsPath, active.uri.fsPath).replace(/\\/g, "/");
    if (rel && !rel.startsWith("..")) {
      const choice = await vscode.window.showQuickPick(
        [
          { label: `Use active file: ${rel}`, path: rel },
          { label: "Pick another .py file", path: null },
        ],
        { placeHolder: "Changed file to analyze" }
      );
      if (!choice) return null;
      if (choice.path) return choice.path;
    }
  }

  const uris = await vscode.window.showOpenDialog({
    canSelectMany: false,
    canSelectFiles: true,
    canSelectFolders: false,
    defaultUri: folder.uri,
    filters: { Python: ["py"] },
    openLabel: "Use as changed file",
  });
  if (!uris || !uris.length) return null;
  const rel = path.relative(folder.uri.fsPath, uris[0].fsPath).replace(/\\/g, "/");
  if (!rel || rel.startsWith("..")) {
    vscode.window.showErrorMessage("SCIA: pick a .py file inside the workspace folder");
    return null;
  }
  return rel;
}

function folderForActiveFile() {
  const folders = vscode.workspace.workspaceFolders || [];
  if (!folders.length) return null;
  const active = vscode.window.activeTextEditor?.document;
  if (active && !active.isUntitled) {
    const hit = folders.find((f) => {
      const rel = path.relative(f.uri.fsPath, active.uri.fsPath);
      return rel && !rel.startsWith("..") && !path.isAbsolute(rel);
    });
    if (hit) return hit;
  }
  return folders[0];
}

async function analyzeImpact() {
  const folder = folderForActiveFile();
  if (!folder) {
    vscode.window.showErrorMessage("SCIA: open a workspace folder first");
    return;
  }

  const changedPath = await pickChangedPath(folder);
  if (!changedPath) return;

  const cfg = vscode.workspace.getConfiguration("scia");
  const base = (cfg.get("apiBaseUrl") || "http://127.0.0.1:8080").replace(/\/$/, "");
  const topK = cfg.get("topK") || 15;
  const token = cfg.get("apiToken") || "";
  const repoPath = folder.uri.fsPath;

  await vscode.window.withProgress(
    {
      location: vscode.ProgressLocation.Notification,
      title: `SCIA: analyzing ${changedPath}`,
      cancellable: false,
    },
    async () => {
      let result;
      try {
        result = await postJson(
          `${base}/analyze`,
          {
            repo_path: repoPath,
            changed_paths: [changedPath],
            tasks: ["T3", "T4"],
            top_k: topK,
          },
          { token: token || undefined, timeoutMs: 60000 }
        );
      } catch (err) {
        const msg = err.message || String(err);
        if (msg.includes("ECONNREFUSED") || msg.includes("fetch failed")) {
          throw new Error(`API not running at ${base}. Start: python scripts/serve_api.py`);
        }
        throw err;
      }

      const doc = await vscode.workspace.openTextDocument({
        content: renderReport(result),
        language: "markdown",
      });
      await vscode.window.showTextDocument(doc, {
        preview: true,
        viewColumn: vscode.ViewColumn.Beside,
      });
      try {
        await vscode.commands.executeCommand("markdown.showPreviewToSide");
      } catch (_) {
        // plain markdown tab is fine
      }
    }
  );
}

function activate(context) {
  context.subscriptions.push(
    vscode.commands.registerCommand("scia.analyzeImpact", async () => {
      try {
        await analyzeImpact();
      } catch (err) {
        vscode.window.showErrorMessage(`SCIA failed: ${err.message || err}`);
      }
    })
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
