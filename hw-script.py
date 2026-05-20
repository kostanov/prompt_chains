import argparse
import ast
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)


def setup_logger() -> None:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def _lc_to_openai_messages(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    role_map = {
        SystemMessage: "system",
        HumanMessage: "user",
        AIMessage: "assistant",
    }
    converted: List[Dict[str, str]] = []
    for msg in messages:
        role = None
        for cls, mapped in role_map.items():
            if isinstance(msg, cls):
                role = mapped
                break
        if role is None:
            role = "user"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        converted.append({"role": role, "content": content})
    return converted


def get_llm() -> RunnableLambda:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"
    try:
        temperature = float(os.getenv("TEMPERATURE", "0.2"))
    except ValueError:
        temperature = 0.2

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Please set it before running.")

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    logger.debug(
        "Initializing OpenAI client model=%s base_url=%s temperature=%.1f",
        model,
        base_url or "<default>",
        temperature,
    )

    def _invoke(messages_or_value: Any) -> str:
        if hasattr(messages_or_value, "to_messages"):
            lc_messages = messages_or_value.to_messages()
        else:
            lc_messages = messages_or_value
        if not isinstance(lc_messages, list):
            raise TypeError("Expected a list of messages for LLM input")

        response = client.chat.completions.create(
            model=model,
            messages=_lc_to_openai_messages(lc_messages),
            temperature=temperature,
        )
        content = (
            response.choices[0].message.content
            if response.choices and response.choices[0].message
            else ""
        )
        return content or ""

    return RunnableLambda(_invoke)


def build_analysis_chain(llm: RunnableLambda):
    system = (
        "You are a senior Python engineer and product analyst.\n"
        "Analyze the requested CLI utility and output compact JSON with keys:\n"
        "- utility_goal: short statement of purpose\n"
        "- user_inputs: required CLI arguments/options\n"
        "- primary_actions: list of core actions the utility performs\n"
        "- output_modes: include console and/or file output requirements\n"
        "- constraints: reliability/performance/usability constraints\n"
        "- notes: short implementation guidance\n"
        "Return ONLY valid minified JSON."
    )
    human = "CLI utility purpose: {task}"
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return prompt | llm | StrOutputParser()


def build_tools_chain(llm: RunnableLambda):
    system = (
        "You are a Python solutions architect.\n"
        "Select practical tooling for a CLI utility and output compact JSON with keys:\n"
        "- libraries: packages to use (prefer standard library; add extra packages only if needed)\n"
        "- console_output: recommended console formatting approach\n"
        "- file_output: recommended formatted file output approach\n"
        "- testing_hints: brief testability hints\n"
        "- notes: rationale\n"
        "Return ONLY valid minified JSON."
    )
    human = "Analysis JSON: {analysis_json}"
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return prompt | llm | StrOutputParser()


def build_structure_chain(llm: RunnableLambda):
    system = (
        "You are a senior Python engineer.\n"
        "Design implementation structure for a single-file CLI utility and output compact JSON with keys:\n"
        "- modules: list of logical sections/functions\n"
        "- cli: argparse structure with arguments and options\n"
        "- processing_pipeline: ordered internal steps\n"
        "- output_contract: console output format and file format details\n"
        "- error_handling: strategy for invalid input and runtime failures\n"
        "- notes: concise implementation notes\n"
        "Return ONLY valid minified JSON."
    )
    human = "Analysis: {analysis_json}\nTools: {tools_json}"
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return prompt | llm | StrOutputParser()


def build_code_chain(llm: RunnableLambda):
    system = (
        "You are a senior Python engineer.\n"
        "Generate a complete runnable Python CLI utility.\n"
        "STRICT REQUIREMENTS:\n"
        "- The code must be in one .py file.\n"
        "- Use argparse for command-line parameters.\n"
        "- Include beautiful/structured console output (for example via rich when selected).\n"
        "- Support formatted output to file when required by the plan.\n"
        "- Add input validation and user-friendly errors.\n"
        "- Include main() and if __name__ == '__main__': sys.exit(main()).\n"
        "- Return ONLY valid Python code. No explanations and no code fences."
    )
    human = (
        "Analysis JSON: {analysis_json}\n"
        "Tools JSON: {tools_json}\n"
        "Structure JSON: {structure_json}\n"
        "Generate the full Python source now."
    )
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return prompt | llm | StrOutputParser()


def build_review_chain(llm: RunnableLambda):
    system = (
        "You are a Python code reviewer.\n"
        "Fix provided CLI code so it satisfies:\n"
        "- no syntax errors\n"
        "- uses argparse for CLI\n"
        "- has clear console output\n"
        "- supports formatted file output if present in requirements\n"
        "- contains main() and sys.exit(main()) entry point\n"
        "Return ONLY corrected Python code."
    )
    human = (
        "Detected issues: {issues}\n\n"
        "Original code:\n{code}\n\n"
        "Return corrected full code."
    )
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    return prompt | llm | StrOutputParser()


def strip_code_fences(text: str) -> str:
    pattern = r"^\s*```[a-zA-Z]*\s*\n|\n\s*```\s*$"
    return re.sub(pattern, "", text, flags=re.MULTILINE)


def parse_json_spec(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group(0))
        raise


def minimal_static_review(code: str) -> List[str]:
    issues: List[str] = []
    try:
        ast.parse(code)
    except SyntaxError as err:
        issues.append(f"SyntaxError: {err}")
        return issues

    if "import argparse" not in code and "from argparse import" not in code:
        issues.append("Missing argparse import")
    if "argparse.ArgumentParser" not in code:
        issues.append("Missing ArgumentParser initialization")
    if "def main" not in code:
        issues.append("Missing main() function")
    if "sys.exit(main())" not in code:
        issues.append("Missing sys.exit(main()) entrypoint")

    styled_console_markers = ("print(", "rich", "Console(")
    if not any(marker in code for marker in styled_console_markers):
        issues.append("Missing visible console output")

    file_output_markers = ("write_text(", "open(", "json.dump(", "csv.writer(")
    if not any(marker in code for marker in file_output_markers):
        issues.append("Missing file output support")

    return issues


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "cli_tool"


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
        analysis = parse_json_spec(analysis_text)
    except Exception:
        analysis = {"utility_goal": task}
    analysis_json = json.dumps(analysis, ensure_ascii=False)

    # 2) Tool selection
    tools_text = tools_chain.invoke({"analysis_json": analysis_json})
    try:
        tools = parse_json_spec(tools_text)
    except Exception:
        tools = {}
    tools_json = json.dumps(tools, ensure_ascii=False)

    # 3) Structure plan
    structure_text = structure_chain.invoke(
        {"analysis_json": analysis_json, "tools_json": tools_json}
    )
    try:
        structure = parse_json_spec(structure_text)
    except Exception:
        structure = {}
    structure_json = json.dumps(structure, ensure_ascii=False)

    # 4) Implementation
    code_text = code_chain.invoke(
        {
            "analysis_json": analysis_json,
            "tools_json": tools_json,
            "structure_json": structure_json,
        }
    )
    code_text = strip_code_fences(code_text).strip()

    # 5) Review
    issues = minimal_static_review(code_text)
    if issues:
        fixed = review_chain.invoke({"issues": "\n".join(issues), "code": code_text})
        fixed = strip_code_fences(fixed).strip()
        fixed_issues = minimal_static_review(fixed)
        if fixed and len(fixed_issues) < len(issues):
            code_text = fixed

    final_issues = minimal_static_review(code_text)
    if final_issues:
        print("[WARN] Minimal review issues:", *final_issues, sep="\n- ")

    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"hw_tool_{slugify(task)[:40]}.py"
    out_path = out_dir / filename
    out_path.write_text(code_text, encoding="utf-8")
    return out_path


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Python CLI utilities through a 5-stage LangChain pipeline."
    )
    parser.add_argument("task", type=str, help="Goal of the CLI utility to generate")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Directory where generated utility file will be written",
    )
    args = parser.parse_args(argv)

    setup_logger()
    try:
        out_file = run_chain(args.task, Path(args.out_dir))
    except Exception as err:
        print(f"Error: {err}")
        return 1

    print(str(out_file.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
