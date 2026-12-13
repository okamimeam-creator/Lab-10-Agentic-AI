require("dotenv").config();
const express = require("express");
const path = require("path");
const fs = require("fs");
const { execFile } = require("child_process");

const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

const { SERPER_API_KEY, GROQ_API_KEY, GEMINI_API_KEY } = process.env;
const GROQ_MODEL = process.env.GROQ_MODEL || "llama-3.3-70b-versatile";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const VENV_PYTHON = path.join(__dirname, ".venv", "Scripts", "python.exe");
const CREW_RUNNER = path.join(__dirname, "crew_runner.py");
const OUTPUT_DIR = path.join(__dirname, "output");

// 1) Serper (Google Search results)
async function searchSerper(topic) {
  const res = await fetch("https://google.serper.dev/search", {
    method: "POST",
    headers: { "X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json" },
    body: JSON.stringify({ q: topic, num: 6 }),
  });
  if (!res.ok) throw new Error("Serper error: " + res.status + " " + (await res.text()));
  const data = await res.json();
  return (data.organic || []).map((r) => ({
    title: r.title,
    link: r.link,
    snippet: r.snippet,
  }));
}

function buildPrompt(topic, results) {
  const context = results
    .map((r, i) => `[${i + 1}] ${r.title}\n${r.snippet}\n${r.link}`)
    .join("\n\n");
  return `Topic: "${topic}"

Neeche Google search results hain. Inki base par topic ka clear, short summary likho
(5-7 lines), phir 3-5 key points bullet form mein do. Jahan zarurat ho source number [1], [2] likho.

Search results:
${context}`;
}

// 2) Groq (LLM)
async function askGroq(prompt) {
  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: "Bearer " + GROQ_API_KEY,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: GROQ_MODEL,
      messages: [{ role: "user", content: prompt }],
      temperature: 0.4,
    }),
  });
  if (!res.ok) throw new Error("Groq error: " + res.status + " " + (await res.text()));
  const data = await res.json();
  return data.choices[0].message.content;
}

// 3) Google Gemini API
async function askGemini(prompt) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${GEMINI_API_KEY}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
  });
  if (!res.ok) throw new Error("Gemini error: " + res.status + " " + (await res.text()));
  const data = await res.json();
  return data.candidates?.[0]?.content?.parts?.map((p) => p.text).join("") || "";
}

app.post("/api/research", async (req, res) => {
  const topic = (req.body.topic || "").trim();
  if (!topic) return res.status(400).json({ error: "Topic likhna zaroori hai" });

  try {
    const results = await searchSerper(topic);
    const prompt = buildPrompt(topic, results);

    // Dono AI parallel chalte hain; ek fail ho to dusra phir bhi dikhega
    const [groq, gemini] = await Promise.allSettled([askGroq(prompt), askGemini(prompt)]);

    res.json({
      topic,
      sources: results,
      groq: groq.status === "fulfilled" ? groq.value : "Error: " + groq.reason.message,
      gemini: gemini.status === "fulfilled" ? gemini.value : "Error: " + gemini.reason.message,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err.message });
  }
});

// 4) CrewAI Multi-Agent System (Researcher -> Writer -> Fact-Check Editor)
app.post("/api/agentic-research", (req, res) => {
  const topic = (req.body.topic || "").trim();
  const mode = req.body.mode === "basic" ? "basic" : "editor";
  if (!topic) return res.status(400).json({ error: "Topic is required" });

  const pythonBin = fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : "python";
  const args = [CREW_RUNNER, "--topic", topic, "--mode", mode, "--json"];

  execFile(pythonBin, args, { cwd: __dirname, timeout: 320000, maxBuffer: 10 * 1024 * 1024 }, (err, stdout, stderr) => {
    if (err) {
      console.error("CrewAI error:", stderr || err.message);
      return res.status(500).json({ error: (stderr || err.message).slice(0, 600) });
    }
    try {
      const lines = stdout.trim().split(/\r?\n/).filter(Boolean);
      const jsonLine = lines.reverse().find((l) => l.trim().startsWith("{"));
      if (!jsonLine) throw new Error("No JSON payload returned by crew_runner.py");
      res.json(JSON.parse(jsonLine));
    } catch (parseErr) {
      console.error("Parse error:", parseErr, stdout);
      res.status(500).json({ error: "Failed to parse CrewAI output: " + parseErr.message });
    }
  });
});

app.get("/api/outputs", (req, res) => {
  if (!fs.existsSync(OUTPUT_DIR)) return res.json({ files: [] });
  const files = fs.readdirSync(OUTPUT_DIR).filter((f) => f.endsWith(".md")).sort();
  res.json({ files });
});

app.get("/api/outputs/:name", (req, res) => {
  const safeName = path.basename(req.params.name);
  const fullPath = path.join(OUTPUT_DIR, safeName);
  if (!safeName.endsWith(".md") || !fs.existsSync(fullPath)) {
    return res.status(404).json({ error: "Report not found" });
  }
  res.json({ name: safeName, content: fs.readFileSync(fullPath, "utf-8") });
});

app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    crewaiVenvReady: fs.existsSync(VENV_PYTHON),
    keysConfigured: {
      serper: Boolean(SERPER_API_KEY),
      groq: Boolean(GROQ_API_KEY),
      gemini: Boolean(GEMINI_API_KEY),
    },
  });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log("Server chal gaya: http://localhost:" + PORT));
