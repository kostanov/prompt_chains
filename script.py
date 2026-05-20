import os
import sys
import json
import re
import ast
import argparse
from pathlib import Path
from typing import Any, Dict, List
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

def setup_logger() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(messages)s",
    )

def _lc_to_openai_messages(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    role_map = {
        SystemMessage: "system",
        HumanMessage: "user",
        AIMessage: "assistant",
    }
    converted: List[Dict[str, str]] = []
    for m in messages:
        role = None
        for cls, r in role_map.items():
            if isinstance(m, cls):
                role = r
                break
        if role is None:
            # Fallback to user
            role = "user"
        content = m.content if isinstance(m.content, str) else str(m.content)
        converted.append({"role": role, "content": content})
    return converted

def get_llm() -> RunnableLambda:
    """Create a Runnable that calls OpenAI Chat Completions API directly.

    Environment:
    - OPENAI_API_KEY: API key (required)
    - OPENAI_BASE_URL: Optional custom base URL
    - OPENAI_MODEL or MODEL: Model name (default: gpt-4o-mini)
    - Optional: TEMPERATURE (float, default 0.2)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"
    try:
        temperature = float(os.getenv("TEMPERATURE", "0.2"))
    except ValueError:
        temperature = 0.2

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Please set it to use the OpenAI client.")

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    logger.debug("Initializing OpenAI client model=%s base_url=%s temperature=%.1f", 
        model, base_url or "<default>", temperature)

    def _invoke(messages_or_value: Any) -> str:
        # ChatPromptTemplate outputs List[BaseMessage] or a ChatPromptValue with .to_messages()
        if hasattr(messages_or_value, "to_messages"):
            lc_messages = messages_or_value.to_messages()
        else:
            lc_messages = messages_or_value
        if not isinstance(lc_messages, list):
            raise TypeError("Expected a list of messages for the LLM input")
        oa_messages = _lc_to_openai_messages(lc_messages)
        resp = client.chat.completions.create(
            model=model,
            messages=oa_messages,
            temperature=temperature,
        )
        content = resp.choices[0].message.content if resp.choices and resp.choices[0].message else ""
        return content or ""

    return RunnableLambda(_invoke)

def build_analysis_chain(llm):
    """Chain 1: Analyze the user's description and output a structured JSON spec."""
    system = (
        "You are a senior Python engineer and product analyst.\\n"
        "Analyze the user's Telegram bot idea and produce a concise JSON spec with keys:\\n"
        "- commands: list of strings like /start, /help, /feature\\n"
        "- handlers: list of handler descriptions (what events/messages to handle)\\n"
        "- response_format: brief notes on how the bot should reply\\n"
        "- needs_database: boolean\\n"
        "- extra_dependencies: list of PyPI packages if needed beyond aiogram\\n"
        "- notes: short implementation notes.\\n"
        "Return ONLY valid minified JSON. No code fences."
    )
    human = "Bot description: {task}"
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", human),
    ])
    return prompt | llm | StrOutputParser()

def build_tools_chain(llm):
    """New Chain 1b: Propose tools/dependencies/APIs given the analysis spec."""
    system = (
        "You are a Python solutions architect. Based on the bot spec JSON, propose tools.\\n"
        "Output compact JSON with keys:\\n"
        "- libraries: list of Python packages (include aiogram 3.x if needed)\\n"
        "- external_apis: list of APIs or data sources used (with brief purpose)\\n"
        "- storage: one of ['none','sqlite','postgres','redis','filesystem']\\n"
        "- notes: short rationale.\\n"
        "Return ONLY minified JSON. No code fences."
    )
    human = "Spec JSON: {spec_json}"
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", human),
    ])
    return prompt | llm | StrOutputParser()

def build_structure_chain(llm):
    """New Chain 2: Design code structure/skeleton before implementation."""
    system = (
        "You are a senior Python engineer. Create a code structure plan for an aiogram 3.x bot.\\n"
        "Given the spec and chosen tools, output JSON with keys:\\n"
        "- files: list of file entries {{path, purpose}}\\n"
        "- routers: list of router names and purposes\\n"
        "- commands: list of commands with handler names\\n"
        "- dependencies: any runtime dependencies to import\\n"
        "- notes: brief implementation notes.\\n"
        "Return ONLY minified JSON. No code fences."
    )
    human = (
        "Spec: {spec_json}\\n"
        "Tools: {tools_json}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", human),
    ])
    return prompt | llm | StrOutputParser()

def build_code_chain(llm):
    """Chain 2: Generate a complete aiogram 3.x bot Python code from the JSON spec."""
    system = (
        "You are a senior Python engineer. Generate a complete, runnable Telegram bot using aiogram 3.x.\\n"
        "STRICT REQUIREMENTS:\\n"
        "- Use aiogram 3.x API (Router, Dispatcher, Command filters).\\n"
        "- Use async def handlers.\\n"
        "- Read token from environment variable BOT_TOKEN.\\n"
        "- No placeholders; the code must run as-is.\\n"
        "- Include a proper async main() and asyncio.run(main()).\\n"
        "- Implement commands/handlers based on the provided JSON spec.\\n"
        "- If external packages are needed, import them and handle absence gracefully when possible.\\n"
        "- Return ONLY valid Python code. No explanations. No code fences."
    )
    human = (
        "JSON Spec: {spec_json}\\n"
        "Tools: {tools_json}\\n"
        "Structure Plan: {structure_json}\\n"
        "Generate the full Python source code now."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", human),
    ])
    return prompt | llm | StrOutputParser()

def build_review_chain(llm):
    """Chain 3: LLM-based reviewer for potential issues (used only if local checks fail)."""
    system = (
        "You are a Python code reviewer. Given Python code for an aiogram 3.x bot,\\n"
        "fix issues to satisfy: no syntax errors, valid imports, correct startup with\\n"
        "async main() and asyncio.run(main()), token read via BOT_TOKEN env var.\\n"
        "Return ONLY corrected code (Python). No explanations. No code fences."
    )
    human = (
        "Issues found: {issues}\\n\\n"
        "Original code:\\n{code}\\n\\n"
        "Provide corrected full code."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", human),
    ])
    return prompt | llm | StrOutputParser()

def strip_code_fences(text: str) -> str:
    """Remove triple backtick fences if the model returns them."""
    pattern = r"^\\s*```[a-zA-Z]*\\s*\\n|\\n\\s*```\\s*$"
    return re.sub(pattern, "", text, flags=re.MULTILINE)

def parse_json_spec(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract a JSON object from the text
        match = re.search(r"\\{[\\s\\S]*\\}", text)
        if match:
            return json.loads(match.group(0))
        raise

def minimal_static_review(code: str) -> List[str]:
    """Perform minimal checks: syntax, required imports, entrypoint, env token usage."""
    issues: List[str] = []

        # Syntax check
    try:
        ast.parse(code)
    except SyntaxError as e:
        issues.append(f"SyntaxError: {e}")
        return issues

    # Import checks
    if "aiogram" not in code:
        issues.append("Missing aiogram import")

    # Startup structure
    if "async def main" not in code:
        issues.append("Missing async def main()")
    if "asyncio.run(main())" not in code:
        issues.append("Missing asyncio.run(main())")

    # BOT_TOKEN usage
    token_ok = re.search(r"os\.getenv\(\s*['\"]BOT_TOKEN['\"]\s*\)", code) is not None
    if not token_ok:
        issues.append("Must read token from BOT_TOKEN environment variable using os.getenv")

    # Dispatcher/Router presence for aiogram 3.x
    if "Dispatcher(" not in code:
        issues.append("Missing Dispatcher initialization (aiogram 3.x)")
    if "Router(" not in code and "include_router" not in code:
        issues.append("Missing Router usage or router inclusion (aiogram 3.x)")

    return issues

def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "bot"    

def run_chain(task: str, out_dir: Path) -> Path:
    llm = get_llm()

    analysis_chain = build_analysis_chain(llm)
    tools_chain = build_tools_chain(llm)
    structure_chain = build_structure_chain(llm)
    code_chain = build_code_chain(llm)
    review_chain = build_review_chain(llm)

    # 1) Analysis
    analysis_text = analysis_chain.invoke({"task": task})
    try:
        spec = parse_json_spec(analysis_text)
    except Exception:
        # Fallback: enforce JSON via a stricter re-ask
        enforce_prompt = ChatPromptTemplate.from_messages([
            ("system", "Return ONLY compact JSON for the bot spec. No prose."),
            ("human", "Bot description: {task}"),
        ])
        analysis_text = (enforce_prompt | llm | StrOutputParser()).invoke({"task": task})
        spec = parse_json_spec(analysis_text)

    spec_json = json.dumps(spec, ensure_ascii=False)

    # 2) Tools
    tools_text = tools_chain.invoke({"spec_json": spec_json})
    try:
        tools = parse_json_spec(tools_text)
    except Exception:
        tools = {}
    tools_json = json.dumps(tools, ensure_ascii=False)

    # 3) Structure
    structure_text = structure_chain.invoke(
        {"spec_json": spec_json, "tools_json": tools_json}
    )
    try:
        structure = parse_json_spec(structure_text)
    except Exception:
        structure = {}
    structure_json = json.dumps(structure, ensure_ascii=False)

    # 4) Code generation
    code_text = code_chain.invoke(
        {
            "spec_json": spec_json,
            "tools_json": tools_json,
            "structure_json": structure_json,
        }
    )
    code_text = strip_code_fences(code_text).strip()

    # 5) Minimal review and one-pass correction if needed
    issues = minimal_static_review(code_text)
    if issues:
        fixed = review_chain.invoke({"issues": "\\n".join(issues), "code": code_text})
        fixed = strip_code_fences(fixed).strip()
        fixed_issues = minimal_static_review(fixed)
        if len(fixed) > 0 and (len(fixed_issues) < len(issues)):
            code_text = fixed

    # Final review before writing
    final_issues = minimal_static_review(code_text)
    if final_issues:
        # Still write the file, but warn in stdout
        print("[WARN] Minimal review found issues:", *final_issues, sep="\\n- ")

    # Write bot file
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"bot_{slugify(task)[:40] or 'bot'}.py"
    out_path = out_dir / fname
    out_path.write_text(code_text, encoding="utf-8")
    return out_path


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a Telegram bot via LangChain pipeline.")
    parser.add_argument(
        "task",
        type=str,
        help="Technical description of the bot (in any language)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Directory to write the generated bot file (default: current directory)",
    )
    args = parser.parse_args(argv)

    try:
        out_file = run_chain(args.task, Path(args.out_dir))
    except Exception as e:
        print(f"Error: {e}")
        return 1

    print(str(out_file.resolve()))
    return 0

if __name__ == "__main__":
    # Example:
    #   python script.py "Бот, который отправляет случайные мемы"
    sys.exit(main())
