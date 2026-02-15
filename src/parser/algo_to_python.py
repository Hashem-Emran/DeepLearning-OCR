"""
Algorithm to Python Code Converter
Translates French pseudocode to executable Python code
"""

import re
from typing import Tuple, Dict, List


class AlgorithmParser:
    """
    Parser for French pseudocode -> Python

    Supports:
    - Algorithme <name>
    - Variables block + typed declarations: A, B, S : Entier
    - Début/Fin
    - Afficher(...) -> print(...)
    - Lire(A) -> A = int(input()) based on declared type
    - Assignments with <- or ←
    - if/else: si (...) alors / sinon / fin si
    - loops: pour ... faire / fin pour ; tant que (...) faire / fin tant que
    """

    def __init__(self):
        self.indentation_level = 0
        self.python_code: List[str] = []
        self.var_types: Dict[str, str] = {}  # e.g. {"a":"entier"}
        self.in_variables_block = False

    # -------------------------
    # Helpers
    # -------------------------
    def get_indent(self) -> str:
        return "    " * self.indentation_level

    def clean_text(self, text: str) -> str:
        text = text.strip()
        # normalize arrows and operators
        text = text.replace("←", "<-")
        text = text.replace("≤", "<=")
        text = text.replace("≥", ">=")
        text = text.replace("≠", "!=")
        text = re.sub(r"\s+", " ", text)
        return text

    def translate_variable_name(self, name: str) -> str:
        """
        Keep your dataset conventions but make them pythonic.
        VAR_0 -> var_0
        LIST_0 -> list_0
        IDX_0 -> idx_0
        Also allow normal names: A -> a, Somme -> somme
        """
        name = name.strip()

        # Normalize common OCR mistakes like "VARO" -> "VAR_0"
        name = re.sub(r"\bVARO\b", "VAR_0", name, flags=re.IGNORECASE)
        name = re.sub(r"\bLISTO\b", "LIST_0", name, flags=re.IGNORECASE)
        name = re.sub(r"\bIDXO\b", "IDX_0", name, flags=re.IGNORECASE)

        return name.lower()

    def translate_operators(self, expr: str) -> str:
        expr = expr.replace(" et ", " and ")
        expr = expr.replace(" ou ", " or ")
        expr = expr.replace(" mod ", " % ")
        expr = expr.replace("÷", "//")
        expr = expr.replace("≤", "<=")
        expr = expr.replace("≥", ">=")
        expr = expr.replace("≠", "!=")
        return expr

    def translate_expression(self, expr: str) -> str:
        expr = expr.strip()

        # functions
        expr = re.sub(r"\btaille\s*\(\s*([^)]+)\)", r"len(\1)", expr, flags=re.IGNORECASE)

        # normalize brackets spacing
        expr = re.sub(r"\s*\[\s*", "[", expr)
        expr = re.sub(r"\s*\]\s*", "]", expr)

        # translate operators
        expr = self.translate_operators(expr)

        # translate variable tokens (VAR_0, LIST_0, IDX_0, A, B, S)
        # We translate ALL identifiers safely, but keep Python keywords/functions
        tokens = re.findall(r"[A-Za-z_]\w*", expr)
        for t in sorted(set(tokens), key=len, reverse=True):
            if t in {"len", "input", "print", "and", "or", "not", "True", "False"}:
                continue
            expr = re.sub(rf"\b{re.escape(t)}\b", self.translate_variable_name(t), expr)

        return expr

    def default_value_for_type(self, t: str) -> str:
        t = t.lower().strip()
        if t in {"entier", "int"}:
            return "0"
        if t in {"réel", "reel", "float"}:
            return "0.0"
        if t in {"chaine", "chaîne", "string", "str"}:
            return '""'
        if t in {"booléen", "booleen", "bool"}:
            return "False"
        # unknown -> None
        return "None"

    def cast_input_for_type(self, var_python: str) -> str:
        t = self.var_types.get(var_python, "").lower()
        if t in {"entier", "int"}:
            return f"{var_python} = int(input())"
        if t in {"réel", "reel", "float"}:
            return f"{var_python} = float(input())"
        if t in {"booléen", "booleen", "bool"}:
            # basic boolean input parsing
            return f"{var_python} = input().strip().lower() in ('1','true','vrai','yes','y')"
        # default string
        return f"{var_python} = input()"

    # -------------------------
    # Parsers
    # -------------------------
    def parse_algorithm_header(self, line: str) -> str | None:
        m = re.match(r"^\s*Algorithme\s+(.+)$", line, flags=re.IGNORECASE)
        if m:
            name = m.group(1).strip()
            return f"# Algorithm: {name}"
        return None

    def parse_variables_keyword(self, line: str) -> str | None:
        if line.strip().lower() == "variables":
            self.in_variables_block = True
            return "# Variables"
        return None

    def parse_block_markers(self, line: str) -> str | None:
        l = line.strip().lower()
        if l in {"début", "debut"}:
            self.in_variables_block = False
            return "# Begin"
        if l == "fin":
            self.in_variables_block = False
            return "# End"
        return None

    def parse_variable_declaration(self, line: str) -> List[str] | None:
        """
        Examples:
        A, B, S : Entier
        i : Entier
        """
        if not self.in_variables_block:
            return None

        m = re.match(r"^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*:\s*([A-Za-zÀ-ÿ_]+)\s*$", line)
        if not m:
            return None

        names_raw = m.group(1)
        type_raw = m.group(2)

        names = [self.translate_variable_name(x.strip()) for x in names_raw.split(",")]
        t = type_raw.lower()

        out = []
        for n in names:
            self.var_types[n] = t
            out.append(f"{n} = {self.default_value_for_type(t)}")
        return [self.get_indent() + x for x in out]

    def parse_assignment(self, line: str) -> str | None:
        if "<-" not in line:
            return None
        parts = line.split("<-", 1)
        left = self.translate_variable_name(parts[0].strip())
        right = self.translate_expression(parts[1].strip())
        return f"{self.get_indent()}{left} = {right}"

    def parse_if(self, line: str) -> str | None:
        m = re.search(r"^\s*si\s*\(\s*(.+?)\s*\)\s*alors\s*$", line, flags=re.IGNORECASE)
        if m:
            cond = self.translate_expression(m.group(1))
            return f"{self.get_indent()}if {cond}:"
        return None

    def parse_else(self, line: str) -> str | None:
        if line.strip().lower() == "sinon":
            return f"{self.get_indent()}else:"
        return None

    def parse_for(self, line: str) -> str | None:
        m = re.search(r"^\s*pour\s+(.+?)\s+dans\s+(.+?)\s+faire\s*$", line, flags=re.IGNORECASE)
        if m:
            it = self.translate_variable_name(m.group(1).strip())
            iterable = self.translate_expression(m.group(2).strip())
            return f"{self.get_indent()}for {it} in {iterable}:"
        return None

    def parse_while(self, line: str) -> str | None:
        m = re.search(r"^\s*tant\s+que\s*\(\s*(.+?)\s*\)\s*faire\s*$", line, flags=re.IGNORECASE)
        if m:
            cond = self.translate_expression(m.group(1))
            return f"{self.get_indent()}while {cond}:"
        return None

    def parse_end_block(self, line: str) -> bool:
        l = line.strip().lower()
        if l in {"fin si", "fin pour", "fin tant que"}:
            if self.indentation_level > 0:
                self.indentation_level -= 1
            return True
        return False

    def parse_afficher(self, line: str) -> str | None:
        # Afficher("x", A, "y") -> print("x", a, "y")
        m = re.match(r"^\s*Afficher\s*\(\s*(.*)\s*\)\s*$", line, flags=re.IGNORECASE)
        if not m:
            return None
        args = m.group(1)

        # translate variable names inside args without breaking strings
        # We'll translate identifiers outside quotes.
        def repl_ident(match):
            ident = match.group(0)
            if ident in {"print"}:
                return ident
            return self.translate_variable_name(ident)

        # Replace identifiers that look like variables
        args2 = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, args)
        return f"{self.get_indent()}print({args2})"

    def parse_lire(self, line: str) -> str | None:
        # Lire(A) -> a = int(input()) depending on declared type
        m = re.match(r"^\s*Lire\s*\(\s*([A-Za-z_]\w*)\s*\)\s*$", line, flags=re.IGNORECASE)
        if not m:
            return None
        var_py = self.translate_variable_name(m.group(1))
        return f"{self.get_indent()}{self.cast_input_for_type(var_py)}"

    def parse_break(self, line: str) -> str | None:
        l = line.strip().lower()
        if l in {"arrêter", "arreter"}:
            return f"{self.get_indent()}break"
        return None

    # -------------------------
    # Main line dispatcher
    # -------------------------
    def parse_line(self, raw: str) -> List[str]:
        line = self.clean_text(raw)
        if not line:
            return []

        # end blocks first (dedent)
        if self.parse_end_block(line):
            return []

        # algorithm header
        alg = self.parse_algorithm_header(line)
        if alg:
            self.in_variables_block = False
            return [alg]

        # keywords
        vkw = self.parse_variables_keyword(line)
        if vkw:
            return [vkw]

        bm = self.parse_block_markers(line)
        if bm:
            return [bm]

        # variable declarations (only inside Variables block)
        decl = self.parse_variable_declaration(line)
        if decl:
            return decl

        # if / else / for / while
        if_stmt = self.parse_if(line)
        if if_stmt:
            self.indentation_level += 1
            return [if_stmt]

        else_stmt = self.parse_else(line)
        if else_stmt:
            # else closes previous if-block level
            if self.indentation_level > 0:
                self.indentation_level -= 1
            out = [else_stmt]
            self.indentation_level += 1
            return out

        for_stmt = self.parse_for(line)
        if for_stmt:
            self.indentation_level += 1
            return [for_stmt]

        while_stmt = self.parse_while(line)
        if while_stmt:
            self.indentation_level += 1
            return [while_stmt]

        # afficher / lire / break
        aff = self.parse_afficher(line)
        if aff:
            return [aff]

        lire = self.parse_lire(line)
        if lire:
            return [lire]

        br = self.parse_break(line)
        if br:
            return [br]

        # assignments
        asg = self.parse_assignment(line)
        if asg:
            return [asg]

        # If user already typed valid python (like: s = a + b), accept it
        # but still translate identifiers to lowercase consistency
        if "=" in line and "<-" not in line:
            # very conservative: keep the line but translate identifiers
            line_py = self.translate_expression(line)
            return [self.get_indent() + line_py]

        # Unknown line: comment it (better than producing invalid python)
        return [self.get_indent() + f"# Unparsed: {raw.strip()}"]

    def convert(self, pseudocode: str) -> str:
        self.python_code = []
        self.indentation_level = 0
        self.var_types = {}
        self.in_variables_block = False

        for raw_line in pseudocode.splitlines():
            parsed_lines = self.parse_line(raw_line)
            for pl in parsed_lines:
                if pl is not None and pl != "":
                    self.python_code.append(pl)

        # safety: close any remaining open blocks
        self.indentation_level = 0
        return "\n".join(self.python_code)


def convert_algorithm_to_python(pseudocode: str) -> str:
    parser = AlgorithmParser()
    return parser.convert(pseudocode)


def validate_python_code(code: str) -> Tuple[bool, str]:
    try:
        compile(code, "<string>", "exec")
        return True, "Code is valid"
    except SyntaxError as e:
        return False, f"Syntax Error: {str(e)}"
    except Exception as e:
        return False, f"Error: {str(e)}"


if __name__ == "__main__":
    demo = """Algorithme Calcul_Somme

Variables
    A, B, S : Entier

Début
    Afficher("Veuillez saisir le premier nombre : ")
    Lire(A)

    Afficher("Veuillez saisir le deuxième nombre : ")
    Lire(B)

    S <- A + B

    Afficher("La somme de ", A, " et ", B, " est : ", S)
Fin
"""
    py = convert_algorithm_to_python(demo)
    print(py)
    print(validate_python_code(py))
