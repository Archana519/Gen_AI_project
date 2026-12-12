"""Execute candidate programs against tests in an isolated subprocess."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass
class ExecResult:
    passed: bool
    error: str = ""


def run_tests(program: str, tests: str, timeout: float = 10.0) -> ExecResult:
    """Run ``program`` followed by ``tests``. Passes if the process exits cleanly."""
    src = program + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidate.py")
        with open(path, "w") as f:
            f.write(src)
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return ExecResult(False, f"Timeout: execution exceeded {timeout}s "
                                     "(possible infinite loop or very slow algorithm).")
    if p.returncode == 0:
        return ExecResult(True)
    err = p.stderr.strip().splitlines()
    # keep the informative tail of the traceback, and drop the temp path
    tail = "\n".join(err[-8:])
    return ExecResult(False, re.sub(r'File "[^"]*candidate.py"', 'File "solution.py"', tail))


CODE_BLOCK = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    """Return the longest fenced code block, or the raw text if none."""
    blocks = CODE_BLOCK.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    if "```" in text:  # unterminated block (generation hit max_tokens)
        return text.split("```", 1)[1].split("\n", 1)[-1].strip()
    return text.strip()
