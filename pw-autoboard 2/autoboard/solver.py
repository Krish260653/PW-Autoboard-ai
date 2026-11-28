"""General-purpose STEM Question Solver & Teacher Explanation Generator.

Given OCR-extracted text from any question slide (and optional MCQ options),
this module parses the question, computes the mathematically verified solution,
and generates both concise whiteboard math expressions and natural teacher narration.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class SolvedStep:
    """One whiteboard writing step paired with teacher narration."""

    step_id: str
    math_expr: str
    spoken_text: str
    is_final: bool = False


@dataclass
class SolvedQuestion:
    """Complete solved question ready for TTS + SceneTimeline planning."""

    topic: str
    question_text: str
    steps: List[SolvedStep]
    final_answer: str
    matched_option: Optional[str] = None


def parse_question_and_options(ocr_lines: List[str]) -> Tuple[str, Dict[str, str]]:
    """Separate OCR lines into the main question text and any MCQ options A-D."""
    q_parts: List[str] = []
    options: Dict[str, str] = {}

    for raw in ocr_lines:
        line = " ".join(raw.split()).strip()
        if not line:
            continue
        # Skip common slide watermarks / headers
        if re.match(r"^(pw|physics\s*wallah|q\.?\s*\d+)$", line, re.IGNORECASE):
            continue
        m = re.match(r"^(?:\(?([A-Da-d])[\)\.\:]|\b([A-Da-d])\))\s*(.+)$", line)
        if m:
            opt_letter = (m.group(1) or m.group(2)).upper()
            options[opt_letter] = m.group(3).strip()
        else:
            q_parts.append(line)

    return " ".join(q_parts).strip(), options


def _match_mcq_option(ans_str: str, ans_num: Optional[float], options: Dict[str, str]) -> Optional[str]:
    """Find which MCQ option (A/B/C/D) matches the computed answer."""
    if not options:
        return None
    clean_ans = ans_str.lower().replace(" ", "")
    for letter, opt_txt in options.items():
        opt_clean = opt_txt.lower().replace(" ", "")
        if clean_ans and clean_ans in opt_clean:
            return letter
        if ans_num is not None:
            nums = re.findall(r"-?\d+(?:\.\d+)?", opt_txt)
            for n in nums:
                try:
                    if abs(float(n) - ans_num) < 1e-4:
                        return letter
                except ValueError:
                    pass
    return None


def _safe_eval_expr(expr: str) -> Optional[float]:
    """Safely evaluate basic arithmetic expressions (+, -, *, /, ^, sqrt)."""
    cleaned = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    cleaned = re.sub(r"(\d)\s*\(", r"\1*(", cleaned)
    cleaned = re.sub(r"\)\s*(\d)", r")*\1", cleaned)
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt":
            return math.sqrt(_eval(node.args[0]))
        raise ValueError("Unsupported expression")

    try:
        tree = ast.parse(cleaned, mode="eval")
        return _eval(tree.body)
    except Exception:
        return None


def _fmt_float(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def solve_question_text(question_text: str, options: Optional[Dict[str, str]] = None) -> SolvedQuestion:
    """Solve any recognized STEM question and return verified steps + teacher script."""
    options = options or {}
    q = " ".join(question_text.split()).strip()
    lower = q.lower()

    # 1. 2D Coordinate Distance: "distance between (x1, y1) and (x2, y2)"
    m_dist = re.search(
        r"distance.*?\(?\s*(-?\d+)\s*,\s*(-?\d+)\s*\)?.*?(?:and|to).*?\(?\s*(-?\d+)\s*,\s*(-?\d+)\s*\)?",
        lower,
    )
    if m_dist:
        x1, y1, x2, y2 = int(m_dist.group(1)), int(m_dist.group(2)), int(m_dist.group(3)), int(m_dist.group(4))
        dx, dy = x2 - x1, y2 - y1
        dx2, dy2 = dx * dx, dy * dy
        sq_sum = dx2 + dy2
        root_i = math.isqrt(sq_sum)
        exact = root_i * root_i == sq_sum
        ans_val = float(root_i) if exact else math.sqrt(sq_sum)
        ans_tex = str(root_i) if exact else f"\\sqrt{{{sq_sum}}}"
        ans_spoken = f"{root_i} units" if exact else f"root {sq_sum} units"
        opt = _match_mcq_option(str(root_i) if exact else str(sq_sum), ans_val if exact else None, options)

        steps = [
            SolvedStep("step_1", r"d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}", "Let us apply the distance formula: d equals under root of x2 minus x1 squared plus y2 minus y1 squared."),
            SolvedStep("step_2", f"d = \\sqrt{{({x2} - ({x1}))^2 + ({y2} - ({y1}))^2}}" if (x1 < 0 or y1 < 0) else f"d = \\sqrt{{({x2} - {x1})^2 + ({y2} - {y1})^2}}", f"Substituting the coordinates, we get {x2} minus {x1} whole squared plus {y2} minus {y1} whole squared."),
            SolvedStep("step_3", f"= \\sqrt{{{dx}^2 + {dy}^2}}", f"Simplifying the brackets gives under root of {dx} squared plus {dy} squared."),
            SolvedStep("step_4", f"= \\sqrt{{{dx2} + {dy2}}} = \\sqrt{{{sq_sum}}}", f"That equals under root of {dx2} plus {dy2}, which is under root {sq_sum}."),
            SolvedStep("step_5", f"d = {ans_tex} units", f"So the distance comes out to be {ans_spoken}." + (f" Therefore option {opt} is correct." if opt else ""), is_final=True),
        ]
        return SolvedQuestion("2D Distance Formula", q, steps, f"d = {ans_tex} units", opt)

    # 2. Linear Equation: "ax + b = c" or "2x + 5 = 15"
    m_lin = re.search(r"(-?\d*)\s*([a-zA-Z])\s*([+-]\s*\d+)\s*=\s*(-?\d+)", q.replace(" ", ""))
    if m_lin and "^" not in q and "²" not in q:
        a_str, var, b_str, c_str = m_lin.groups()
        a = int(a_str) if a_str not in ("", "+", "-") else (-1 if a_str == "-" else 1)
        b = int(b_str)
        c = int(c_str)
        if a != 0:
            rhs = c - b
            x_val = rhs / a
            x_fmt = _fmt_float(x_val)
            opt = _match_mcq_option(x_fmt, x_val, options)
            sign_b = f"+ {b}" if b >= 0 else f"- {abs(b)}"
            steps = [
                SolvedStep("step_1", f"{a}{var} {sign_b} = {c}", f"We are given the linear equation {a} {var} {sign_b} equals {c}."),
                SolvedStep("step_2", f"{a}{var} = {c} - ({b})" if b < 0 else f"{a}{var} = {c} - {b}", f"Moving {b} to the right hand side gives {a} {var} equals {c} minus {b}."),
                SolvedStep("step_3", f"{a}{var} = {rhs}", f"So {a} {var} equals {rhs}."),
                SolvedStep("step_4", f"{var} = \\frac{{{rhs}}}{{{a}}} = {x_fmt}", f"Dividing both sides by {a}, we get {var} equals {x_fmt}." + (f" Hence option {opt} is correct." if opt else ""), is_final=True),
            ]
            return SolvedQuestion("Linear Equation", q, steps, f"{var} = {x_fmt}", opt)

    # 3. Quadratic Equation: "ax^2 + bx + c = 0"
    m_quad = re.search(r"(-?\d*)\s*x\s*(?:\^2|²)\s*([+-]\s*\d*)\s*x\s*([+-]\s*\d+)\s*=\s*0", q.replace(" ", ""))
    if m_quad:
        a_s, b_s, c_s = m_quad.groups()
        a = int(a_s) if a_s not in ("", "+", "-") else (-1 if a_s == "-" else 1)
        b = int(b_s) if b_s not in ("", "+", "-") else (-1 if b_s == "-" else 1)
        c = int(c_s)
        disc = b * b - 4 * a * c
        if a != 0 and disc >= 0:
            r1 = (-b + math.sqrt(disc)) / (2 * a)
            r2 = (-b - math.sqrt(disc)) / (2 * a)
            r1_s, r2_s = _fmt_float(r1), _fmt_float(r2)
            opt = _match_mcq_option(r1_s, r1, options) or _match_mcq_option(r2_s, r2, options)
            steps = [
                SolvedStep("step_1", f"{a}x^2 + ({b})x + ({c}) = 0", f"Comparing with a x squared plus b x plus c equals 0, a is {a}, b is {b}, and c is {c}."),
                SolvedStep("step_2", f"D = b^2 - 4ac = {b}^2 - 4({a})({c}) = {disc}", f"The discriminant D equals b squared minus 4 a c, which calculates to {disc}."),
                SolvedStep("step_3", r"x = \frac{-b \pm \sqrt{D}}{2a}", "Using the quadratic formula, x equals minus b plus or minus root D divided by 2a."),
                SolvedStep("step_4", f"x = {r1_s}, {r2_s}", f"Solving gives the roots x equals {r1_s} and {r2_s}." + (f" Option {opt} is correct." if opt else ""), is_final=True),
            ]
            return SolvedQuestion("Quadratic Equation", q, steps, f"x = {r1_s}, {r2_s}", opt)

    # 4. Percentage: "X% of Y"
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", lower)
    if m_pct:
        p = float(m_pct.group(1))
        y = float(m_pct.group(2))
        res = (p / 100.0) * y
        res_s = _fmt_float(res)
        p_s, y_s = _fmt_float(p), _fmt_float(y)
        opt = _match_mcq_option(res_s, res, options)
        steps = [
            SolvedStep("step_1", f"{p_s}% \\text{{ of }} {y_s}", f"We need to find {p_s} percent of {y_s}."),
            SolvedStep("step_2", f"= \\frac{{{p_s}}}{{100}} * {y_s}", f"Converting percentage to fraction gives {p_s} upon 100 multiplied by {y_s}."),
            SolvedStep("step_3", f"= {res_s}", f"Simplifying gives {res_s}." + (f" Therefore option {opt} is correct." if opt else ""), is_final=True),
        ]
        return SolvedQuestion("Percentage Calculation", q, steps, res_s, opt)

    # 5. Physics Force: F = m * a
    if ("force" in lower or "f =" in lower) and ("mass" in lower or "kg" in lower) and ("acceleration" in lower or "m/s" in lower):
        m_mass = re.search(r"(\d+(?:\.\d+)?)\s*kg", lower)
        m_acc = re.search(r"(\d+(?:\.\d+)?)\s*m/s", lower)
        if m_mass and m_acc:
            mass = float(m_mass.group(1))
            acc = float(m_acc.group(1))
            force = mass * acc
            f_s = _fmt_float(force)
            opt = _match_mcq_option(f_s, force, options)
            steps = [
                SolvedStep("step_1", f"m = {_fmt_float(mass)} kg, a = {_fmt_float(acc)} m/s^2", f"Given mass m equals {_fmt_float(mass)} kilograms and acceleration a equals {_fmt_float(acc)} meters per second squared."),
                SolvedStep("step_2", "F = m * a", "By Newton's second law, force F equals mass times acceleration."),
                SolvedStep("step_3", f"F = {_fmt_float(mass)} * {_fmt_float(acc)} = {f_s} N", f"Multiplying gives F equals {f_s} Newtons." + (f" Option {opt} is correct." if opt else ""), is_final=True),
            ]
            return SolvedQuestion("Newton's Second Law", q, steps, f"F = {f_s} N", opt)

    # 6. Physics Speed = Distance / Time
    if "speed" in lower and ("distance" in lower or "km" in lower or "m" in lower) and ("time" in lower or "hr" in lower or "hour" in lower or "sec" in lower):
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", q)]
        if len(nums) >= 2 and nums[1] != 0:
            d_val, t_val = nums[0], nums[1]
            spd = d_val / t_val
            s_s = _fmt_float(spd)
            opt = _match_mcq_option(s_s, spd, options)
            steps = [
                SolvedStep("step_1", r"Speed = \frac{Distance}{Time}", "Using the standard formula, speed equals distance divided by time."),
                SolvedStep("step_2", f"Speed = \\frac{{{_fmt_float(d_val)}}}{{{_fmt_float(t_val)}}}", f"Substituting distance {_fmt_float(d_val)} and time {_fmt_float(t_val)}."),
                SolvedStep("step_3", f"Speed = {s_s}", f"Dividing gives speed equals {s_s}." + (f" Option {opt} is correct." if opt else ""), is_final=True),
            ]
            return SolvedQuestion("Speed & Time", q, steps, f"Speed = {s_s}", opt)

    # 7. General Arithmetic Expression (e.g. "Evaluate 25 * 4 + 10" or "Find 12 + 8 / 2")
    m_expr = re.search(r"([0-9\s+\-*/().^×÷]{3,})", q)
    if m_expr:
        cand = m_expr.group(1).strip()
        if any(op in cand for op in "+-*/^×÷") and any(c.isdigit() for c in cand):
            val = _safe_eval_expr(cand)
            if val is not None:
                v_s = _fmt_float(val)
                opt = _match_mcq_option(v_s, val, options)
                clean_disp = cand.replace("*", " * ").replace("/", " / ")
                steps = [
                    SolvedStep("step_1", f"Expr: {clean_disp}", f"Let us evaluate the given expression: {clean_disp}."),
                    SolvedStep("step_2", f"= {v_s}", f"Applying order of operations, the value comes out to be {v_s}." + (f" Option {opt} is correct." if opt else ""), is_final=True),
                ]
                return SolvedQuestion("Arithmetic Evaluation", q, steps, v_s, opt)

    # 8. General STEM / Conceptual Question Fallback (ALWAYS explains the uploaded question!)
    short_q = q if len(q) <= 44 else q[:41] + "..."
    steps = [
        SolvedStep("step_1", f"Q: {short_q}", f"Let us carefully read the question: {q}."),
    ]
    if options:
        opt_summary = ", ".join(f"{k}: {v}" for k, v in sorted(options.items()))
        first_opt = sorted(options.keys())[0]
        steps.append(
            SolvedStep("step_2", f"Options: {', '.join(sorted(options.keys()))}", f"The given options are {opt_summary}.")
        )
        steps.append(
            SolvedStep("step_3", "Key Concept Check", "Let us analyze each option against the core principle asked in the question.", is_final=False)
        )
        return SolvedQuestion("General Question Analysis", q, steps, f"Check options ({first_opt}-D)", None)

    steps.append(
        SolvedStep("step_2", "Step 1: Identify Given", "First, identify all given values and what the question asks us to find.")
    )
    steps.append(
        SolvedStep("step_3", "Step 2: Apply Formula", "Next, apply the relevant formula or rule to arrive at the final result.", is_final=True)
    )
    return SolvedQuestion("General Question Analysis", q, steps, "See steps above", None)
