"""The grader every task carries (copied verbatim to tests/grade.py; standard library only).

    python3 /tests/grade.py [answer.json] [expected.json] [reward dir]

Reads the agent's /app/answer.json and the measured answer in /tests/expected.json, and writes
/logs/verifier/reward.json ({"reward": 0 or 1}) plus grade.json saying why. Anything that is not exactly a valid
answer (missing file, broken JSON, wrong type, an option that does not exist) scores 0.

expected.json:
  {"kind": "choice", "answer": "yes", "options": ["yes", "no"]}
  {"kind": "index",  "answer": 3, "n": 8}            images are numbered 1..n
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def read_answer(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "no answer file"
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return None, f"answer file is not valid JSON ({type(e).__name__})"
    if not isinstance(data, dict) or "answer" not in data:
        return None, 'answer file has no "answer" field'
    return data["answer"], ""


def grade(answer, expected: dict) -> tuple[float, str]:
    kind = expected["kind"]
    if kind == "choice":
        if not isinstance(answer, str):
            return 0.0, f"expected one of {expected['options']} as a string"
        got = answer.strip().lower()
        if got not in [o.lower() for o in expected["options"]]:
            return 0.0, f"{answer!r} is not one of {expected['options']}"
        ok = got == str(expected["answer"]).lower()
        return (1.0, "correct") if ok else (0.0, f"answered {got!r}, measured {expected['answer']!r}")
    if kind == "index":
        if isinstance(answer, bool) or not isinstance(answer, (int, str)):
            return 0.0, f"expected an image number 1..{expected['n']}"
        try:
            got = int(str(answer).strip())
        except ValueError:
            return 0.0, f"{answer!r} is not an image number"
        if not 1 <= got <= int(expected["n"]):
            return 0.0, f"{got} is outside 1..{expected['n']}"
        ok = got == int(expected["answer"])
        return (1.0, "correct") if ok else (0.0, f"answered image {got}, measured image {expected['answer']}")
    return 0.0, f"unknown answer kind {kind!r}"


def main(argv: list[str]) -> int:
    answer_path = Path(argv[1] if len(argv) > 1 else "/app/answer.json")
    expected_path = Path(argv[2] if len(argv) > 2 else "/tests/expected.json")
    out = Path(argv[3] if len(argv) > 3 else "/logs/verifier")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    answer, problem = read_answer(answer_path)
    reward, why = (0.0, problem) if problem else grade(answer, expected)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.json").write_text(json.dumps({"reward": reward}), encoding="utf-8")
    (out / "grade.json").write_text(json.dumps({"reward": reward, "why": why, "answer": answer}), encoding="utf-8")
    print(f"reward {reward}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
