import argparse
import asyncio
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv

os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

load_dotenv(override=False)

from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool


def get_key(*names):
    for name in names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    return None


GOOGLE_API_KEY = get_key("GOOGLE_API_KEY", "GEMINI_API_KEY")
SERPER_API_KEY = get_key("SERPER_API_KEY")
GROQ_API_KEY = get_key("GROQ_API_KEY")

if GOOGLE_API_KEY:
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
if SERPER_API_KEY:
    os.environ["SERPER_API_KEY"] = SERPER_API_KEY
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY


def check_serper():
    if not SERPER_API_KEY:
        return False
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": "artificial intelligence"},
            timeout=15,
        )
        return r.status_code == 200
    except requests.RequestException:
        return False


def fetch_serper_sources(topic, num=6):
    if not SERPER_API_KEY:
        return []
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": topic, "num": num},
            timeout=20,
        )
        if r.status_code != 200:
            return []
        data = r.json()
        return [
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
            for item in data.get("organic", [])
        ]
    except requests.RequestException:
        return []


def gemini_candidates():
    defaults = [
        os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
    ]
    defaults = list(dict.fromkeys([d for d in defaults if d]))
    if not GOOGLE_API_KEY:
        return []
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": GOOGLE_API_KEY},
            timeout=15,
        )
        if r.status_code != 200:
            return defaults
        bad = (
            "tts",
            "image",
            "audio",
            "transcribe",
            "omni",
            "robotics",
            "computer",
            "live",
            "customtools",
            "lyria",
            "veo",
        )
        names = [
            m["name"].replace("models/", "")
            for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
        ]
        names = [
            n
            for n in names
            if n.startswith("gemini") and "flash" in n and not any(b in n for b in bad)
        ]
        return names[:8] or defaults
    except requests.RequestException:
        return defaults


def probe_gemini(name):
    t = time.time()
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent",
            params={"key": GOOGLE_API_KEY},
            json={"contents": [{"parts": [{"text": "Say hello in one word"}]}]},
            timeout=15,
        )
        return name, r.status_code, round(time.time() - t, 2)
    except requests.RequestException:
        return name, "timeout", round(time.time() - t, 2)


def discover_providers(fast=True):
    """Find working LLM providers (Gemini + Groq chat models), fastest first."""
    providers = []

    if GOOGLE_API_KEY:
        cands = gemini_candidates()
        if fast:
            cands = cands[:4]
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(probe_gemini, cands))
        ok = sorted([x for x in results if x[1] == 200], key=lambda x: x[2])
        for name, _, _ in ok:
            providers.append(
                {
                    "label": f"gemini/{name}",
                    "model": f"gemini/{name}",
                    "api_key": GOOGLE_API_KEY,
                }
            )

    if GROQ_API_KEY:
        preferred = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        try:
            r = requests.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                timeout=15,
            )
            if r.status_code == 200:
                bad = ("whisper", "tts", "guard", "safeguard", "playai")
                ids = [
                    m["id"]
                    for m in r.json().get("data", [])
                    if not any(b in m["id"].lower() for b in bad)
                ]
                ordered = []
                for candidate in [preferred, "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]:
                    if candidate in ids and candidate not in ordered:
                        ordered.append(candidate)
                for m_id in ids:
                    if m_id not in ordered:
                        ordered.append(m_id)
                for m_id in ordered[:2]:
                    providers.append(
                        {
                            "label": f"groq/{m_id}",
                            "model": f"groq/{m_id}",
                            "api_key": GROQ_API_KEY,
                        }
                    )
        except requests.RequestException:
            if preferred:
                providers.append(
                    {
                        "label": f"groq/{preferred}",
                        "model": f"groq/{preferred}",
                        "api_key": GROQ_API_KEY,
                    }
                )

    return providers


def make_llm(provider, temperature=0.5):
    return LLM(
        model=provider["model"],
        api_key=provider["api_key"],
        temperature=temperature,
        timeout=90,
        max_retries=1,
    )


def build_agents(llm, tools, verbose=False):
    researcher = Agent(
        role="Senior Researcher",
        goal="Uncover groundbreaking technologies and verified facts in {topic}",
        verbose=verbose,
        memory=False,
        backstory=(
            "Driven by curiosity, you're at the forefront of innovation, "
            "eager to explore and share knowledge that could change the world"
        ),
        tools=tools,
        llm=llm,
        allow_delegation=False,
        max_iter=4,
        max_execution_time=180,
    )
    writer = Agent(
        role="Senior Writer",
        goal="Narrate compelling tech stories about {topic}",
        verbose=verbose,
        memory=False,
        backstory=(
            "You are working on writing a new opinion piece about the topic: {topic}. "
            "You base your writing on the work of the news Researcher, who provides an outline "
            "and relevant context about the topic. "
            "You follow the main objectives and direction of the outline, "
            "as provided by the news Researcher. "
            "You also provide objective and impartial insights "
            "and back them up with information provided by the news Researcher. "
            "You acknowledge in your opinion piece when your statements are opinions "
            "as opposed to objective statements."
        ),
        tools=[],
        llm=llm,
        allow_delegation=False,
        max_iter=4,
        max_execution_time=180,
    )
    return researcher, writer


def build_tasks(researcher, writer, tools):
    research_task = Task(
        description=(
            "1. Prioritize the latest trends, key players, and noteworthy news on {topic}.\n"
            "2. Identify the target audience, considering their interests and pain points.\n"
            "3. Develop a detailed content outline including an introduction, key points, and a call to action.\n"
            "4. Include SEO keywords and relevant data or sources."
        ),
        expected_output="A comprehensive 3 paragraphs long report on the latest trends and verified facts about {topic}",
        tools=tools,
        agent=researcher,
    )
    writer_task = Task(
        description=(
            "1. Use the research data to craft a compelling blog post on {topic}.\n"
            "2. Incorporate SEO keywords naturally.\n"
            "3. Sections/Subtitles are properly named in an engaging manner.\n"
            "4. Ensure the post is structured with an engaging introduction, insightful body, and a summarizing conclusion.\n"
            "5. Proofread for grammatical errors and alignment with the brand's voice."
        ),
        expected_output="A 4 paragraph article on {topic} advancements formatted as markdown.",
        tools=[],
        agent=writer,
    )
    return research_task, writer_task


def build_crew(llm, tools, mode="editor", verbose=False):
    researcher, writer = build_agents(llm, tools, verbose=verbose)
    t1, t2 = build_tasks(researcher, writer, tools)
    if mode == "basic":
        return Crew(
            agents=[researcher, writer],
            tasks=[t1, t2],
            process=Process.sequential,
            verbose=verbose,
        ), [t1, t2]

    editor = Agent(
        role="Fact-Check Editor",
        goal="Verify every claim in the article against the researcher's report and flag unsupported claims",
        backstory="You are a strict editor. You only accept claims that appear in the research report.",
        tools=[],
        llm=llm,
        allow_delegation=False,
        verbose=verbose,
        max_iter=4,
        max_execution_time=180,
    )
    t3 = Task(
        description=(
            "Compare the writer's article with the researcher's report. "
            "List every claim in the article that is NOT supported by the report, "
            "then give a corrected version of the article."
        ),
        expected_output="A list of unsupported claims followed by a corrected markdown article.",
        agent=editor,
        context=[t1, t2],
    )
    return Crew(
        agents=[researcher, writer, editor],
        tasks=[t1, t2, t3],
        process=Process.sequential,
        verbose=verbose,
    ), [t1, t2, t3]


def save_output(result_text, topic, suffix=""):
    os.makedirs("output", exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:50] or "article"
    path = f"output/{slug}{suffix}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(result_text))
    return path


def classify_error(e):
    s = f"{type(e).__name__} {e}".lower()
    if any(k in s for k in ("503", "unavailable", "overloaded", "high demand")):
        return "busy"
    if any(k in s for k in ("429", "rate limit", "quota", "resource_exhausted")):
        return "ratelimit"
    if any(k in s for k in ("timeout", "timed out")):
        return "timeout"
    if any(k in s for k in ("401", "403", "api key", "permission", "unauthorized")):
        return "auth"
    if any(k in s for k in ("404", "not found", "no longer available")):
        return "notfound"
    if any(k in s for k in ("connection", "network", "dns")):
        return "network"
    return "other"


async def run_crew_pipeline(topic, mode="editor", temperature=0.5, verbose=False, save=True):
    start_ts = time.time()
    providers = discover_providers(fast=True)
    if not providers:
        raise RuntimeError("No working Gemini or Groq model found. Check .env API keys.")

    tools = []
    serper_ok = check_serper()
    if serper_ok:
        try:
            tools = [SerperDevTool()]
        except Exception:
            tools = []

    sources = fetch_serper_sources(topic) if serper_ok else []

    errors = []
    for p in providers:
        for attempt in range(1, 3):
            try:
                crew, tasks = build_crew(make_llm(p, temperature), tools, mode=mode, verbose=verbose)
                result = await asyncio.wait_for(
                    crew.kickoff_async(inputs={"topic": topic}),
                    timeout=300,
                )
                task_outputs = []
                for t in tasks:
                    raw = ""
                    if getattr(t, "output", None) is not None:
                        raw = getattr(t.output, "raw", str(t.output))
                    task_outputs.append(raw)

                final_text = str(result)
                suffix = "_edited" if mode == "editor" else ""
                saved_path = save_output(final_text, topic, suffix=suffix) if save else None

                return {
                    "topic": topic,
                    "mode": mode,
                    "model_used": p["label"],
                    "serper_enabled": bool(tools),
                    "sources": sources,
                    "research_report": task_outputs[0] if len(task_outputs) > 0 else "",
                    "draft_article": task_outputs[1] if len(task_outputs) > 1 else "",
                    "editor_review": task_outputs[2] if len(task_outputs) > 2 else "",
                    "final_output": final_text,
                    "saved_file": saved_path,
                    "duration_seconds": round(time.time() - start_ts, 2),
                }
            except asyncio.TimeoutError:
                errors.append(f"{p['label']} (try {attempt}): timeout")
            except Exception as e:
                kind = classify_error(e)
                errors.append(f"{p['label']} (try {attempt}): {kind}: {str(e)[:140]}")
                if kind in ("auth", "notfound"):
                    break
                if attempt < 2:
                    await asyncio.sleep(5 if kind in ("busy", "ratelimit") else 2)

    raise RuntimeError("All models failed: " + " | ".join(errors))


def main():
    parser = argparse.ArgumentParser(description="CrewAI Multi-Agent Topic Research Runner")
    parser.add_argument("--topic", required=True, help="Research topic")
    parser.add_argument("--mode", choices=["basic", "editor"], default="editor", help="2-agent basic or 3-agent editor crew")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    payload = asyncio.run(
        run_crew_pipeline(
            topic=args.topic,
            mode=args.mode,
            temperature=args.temperature,
            verbose=args.verbose,
            save=not args.no_save,
        )
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"Model: {payload['model_used']} | Duration: {payload['duration_seconds']}s | Saved: {payload['saved_file']}")
        print("\n" + "=" * 60 + "\n")
        print(payload["final_output"])


if __name__ == "__main__":
    main()
