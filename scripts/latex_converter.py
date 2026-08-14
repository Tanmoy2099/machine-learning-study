import re
import os

ROOT_DIR = "/Users/tan/dev/knowledge base/Machine Learning"
FILE_PATTERN = re.compile(r".*\.md$")
EXCLUDE_DIRS = {".git", ".agents", ".claude", ".codex", "venv", "node_modules", "graphify-out", ".pytest_cache", "docs"}

MATH_WORDS = {
    "log", "ln", "exp", "sqrt", "cos", "sin", "tan", "sigmoid", "tanh", "relu", "softmax", "det", "lim", "argmin", "argmax"
}

NON_MATH_WORDS = {
    "total", "loss", "candidate", "candidates", "query", "weights", "bias", "biases", "learning_rate", "epochs", 
    "inputs", "outputs", "shape", "layers", "network", "dataset", "samples", "features", "index", "indices", 
    "counter", "vector", "matrix", "tensor", "scalar", "parabola", "hyperplane", "descent", "normal", 
    "equations", "regularization", "ridge", "lasso", "elastic", "net", "loss_function", "cost", "objective", 
    "score", "scores", "true", "false", "yes", "no", "and", "or", "not", "python", "numpy", "pytorch", "epoch", 
    "layer", "model", "models", "gradient", "gradients"
}

def to_latex(expr):
    # Strip backticks
    expr = expr.strip("`")
    
    # Check if it looks like code, not math
    if any(keyword in expr for keyword in ["print(", "def ", "import ", "class ", "return ", "numpy", "np.", "torch.", "plt.", "fig.", "ax.", "os.", "sys.", "open("]):
        return "`" + expr + "`"
    
    # Specific exact replacements
    exact_replacements = {
        "x_1, ..., x_n": r"x_1, \dots, x_n",
        "h_1, ..., h_T": r"h_1, \dots, h_T",
        "x_1, ..., x_T": r"x_1, \dots, x_T",
        "w = [w_1, ..., w_n]": r"\mathbf{w} = [w_1, \dots, w_n]",
        "y_2 − y_1": r"y_2 - y_1",
        "x_2 − x_1": r"x_2 - x_1",
        "(y_2 − y_1) / (x_2 − x_1)": r"\frac{y_2 - y_1}{x_2 - x_1}",
        "x_0": r"x_0",
        "x_1": r"x_1",
        "x_2": r"x_2",
        "x_3": r"x_3",
        "x_t": r"x_t",
        "h_0": r"h_0",
        "h_1": r"h_1",
        "h_2": r"h_2",
        "h_3": r"h_3",
        "h_t": r"h_t",
        "h_{t-1}": r"h_{t-1}",
        "z_1": r"z_1",
        "z_2": r"z_2",
        "z_3": r"z_3",
        "z_t": r"z_t",
        "W_xh": r"\mathbf{W}_{xh}",
        "W_hh": r"\mathbf{W}_{hh}",
        "b_h": r"\mathbf{b}_h",
        "W_1": r"\mathbf{W}_1",
        "W_2": r"\mathbf{W}_2",
        "b_1": r"\mathbf{b}_1",
        "b_2": r"\mathbf{b}_2",
        "d_model": r"d_{\text{model}}",
        "d_ff": r"d_{\text{ff}}",
        "QKᵀ": r"\mathbf{Q}\mathbf{K}^T",
        "QK^T": r"\mathbf{Q}\mathbf{K}^T",
        "FFN(x)": r"\text{FFN}(\mathbf{x})",
        "xW_enc": r"\mathbf{x}\mathbf{W}_{\text{enc}}",
        "log σ²": r"\log \sigma^2",
        "log(0.3²)": r"\log(0.3^2)",
        "||[1,0,1]||₂": r"\|[1,0,1]\|_2",
        "||[1,1,0]||₂": r"\|[1,1,0]\|_2",
        "||u||₂": r"\|\mathbf{u}\|_2",
        "||v||₂": r"\|\mathbf{v}\|_2",
        "||w||₂²": r"\|\mathbf{w}\|_2^2",
        "||w||₁": r"\|\mathbf{w}\|_1",
        "xW + b": r"\mathbf{X}\mathbf{W} + \mathbf{b}",
        "XW + b": r"\mathbf{X}\mathbf{W} + \mathbf{b}",
        "Xw + b": r"\mathbf{X}\mathbf{w} + b",
        "w · x + b": r"\mathbf{w} \cdot \mathbf{x} + b",
        "y_i − ŷ_i": r"y_i - \hat{y}_i",
        "x_i − x̄": r"x_i - \bar{x}",
        "y_i − ȳ": r"y_i - \bar{y}",
        "∂f/∂x_1": r"\frac{\partial f}{\partial x_1}",
        "∂f/∂x_2": r"\frac{\partial f}{\partial x_2}",
        "∂f/∂x_n": r"\frac{\partial f}{\partial x_n}",
        "∂f/∂x": r"\frac{\partial f}{\partial x}",
        "∂f/∂y": r"\frac{\partial f}{\partial y}",
        "∂L/∂w₁": r"\frac{\partial L}{\partial w_1}",
        "∂L/∂w₂": r"\frac{\partial L}{\partial w_2}",
        "w₁² + 10w₂²": r"w_1^2 + 10w_2^2",
        "w_t − 2": r"w_t - 2",
        "1 − 2α": r"1 - 2\alpha",
        "L(w)": r"L(w)",
        "L(w₁, w₂)": r"L(w_1, w_2)",
    }

    if expr in exact_replacements:
        return "$" + exact_replacements[expr] + "$"

    latex = expr
    
    # Common macro replacements
    latex = latex.replace("QKᵀ", r"\mathbf{Q}\mathbf{K}^T")
    latex = latex.replace("QK^T", r"\mathbf{Q}\mathbf{K}^T")
    latex = latex.replace("d_model", r"d_{\text{model}}")
    latex = latex.replace("d_ff", r"d_{\text{ff}}")
    latex = latex.replace("FFN(x)", r"\text{FFN}(\mathbf{x})")
    latex = latex.replace("xW_enc", r"\mathbf{x}\mathbf{W}_{\text{enc}}")
    
    # Vector norms
    latex = re.sub(r'\|\|([a-zA-Z])\|\|_([12])', lambda m: f"\\|\\mathbf{{{m.group(1)}}}\\|_{m.group(2)}", latex)
    latex = re.sub(r'\|\|([a-zA-Z])\|\|', lambda m: f"\\|\\mathbf{{{m.group(1)}}}\\|", latex)
    
    # Derivatives like df/dx, dy/dx, dy/du, du/dx, dL/dw, dL/db
    latex = re.sub(r'\bd([a-zA-Z])/d([a-zA-Z])\b', lambda m: f"\\frac{{d{m.group(1)}}}{{d{m.group(2)}}}", latex)
    latex = re.sub(r'\b∂([a-zA-Z])/∂([a-zA-Z])\b', lambda m: f"\\frac{{\\partial {m.group(1)}}}{{\\partial {m.group(2)}}}", latex)
    
    # Subscripts like x_i -> x_i, W_xh -> \mathbf{W}_{xh} (only bold the main letter if it's W, X, Y, Z, Q, K, V, u, v, w, x, y, z)
    def subscript_repl(m):
        base, sub = m.group(1), m.group(2)
        formatted_sub = f"{{{sub}}}" if len(sub) > 1 else sub
        if base in ["u", "v", "w", "x", "y", "z", "A", "B", "C", "D", "W", "X", "Y", "Z", "Q", "K", "V", "P"]:
            if base in ["W", "X", "Y", "Z"] or (base in ["u", "v", "w", "x", "y", "z"] and sub in ["enc", "dec", "model", "ff"]):
                return f"\\mathbf{{{base}}}_{{{formatted_sub}}}"
            return f"{base}_{formatted_sub}"
        return f"{base}_{formatted_sub}"

    latex = re.sub(r'\b([a-zA-Z]+)_([a-zA-Z0-9\-+]+)\b', subscript_repl, latex)
    
    # Operators (with trailing spaces)
    latex = latex.replace("·", r"\cdot ")
    latex = latex.replace("×", r"\times ")
    latex = latex.replace("−", "-")
    latex = latex.replace("≈", r"\approx ")
    latex = latex.replace("≠", r"\neq ")
    latex = latex.replace("≤", r"\leq ")
    latex = latex.replace("≥", r"\geq ")
    latex = latex.replace("→", r"\rightarrow ")
    latex = latex.replace("←", r"\leftarrow ")
    
    # Greek letters
    greek = {
        "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\epsilon ",
        "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ", "ι": r"\iota ", "κ": r"\kappa ",
        "λ": r"\lambda ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ",
        "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "υ": r"\upsilon ", "φ": r"\phi ",
        "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ", "Σ": r"\sum ", "∏": r"\prod ",
        "∇": r"\nabla ", "∂": r"\partial ", "ᾱ": r"\bar{\alpha} ", "Δ": r"\Delta "
    }
    for char, lat in greek.items():
        latex = latex.replace(char, lat)

    # Square roots
    latex = re.sub(r'√\(([^)]+)\)', lambda m: f"\\sqrt{{{m.group(1)}}} ", latex)
    latex = re.sub(r'√([a-zA-Z0-9_]+)', lambda m: f"\\sqrt{{{m.group(1)}}} ", latex)
    latex = latex.replace("√", r"\sqrt ")

    # Powers like x² -> x^2, x³ -> x^3, etc.
    latex = latex.replace("²", "^2")
    latex = latex.replace("³", "^3")
    latex = latex.replace("⁴", "^4")
    latex = latex.replace("⁵", "^5")

    # Functions - using lambdas to protect backslashes
    for func in MATH_WORDS:
        latex = re.sub(rf'\b{func}\b', lambda m, f=func: f"\\{f} " if f not in ["sigmoid", "relu", "softmax"] else f"\\text{{{f}}} ", latex)

    # Bold vectors and matrices (u, v, w, x, y, z, and A, B, C, W, X, Y, Z, Q, K, V)
    # Only if they are standalone single letters, NOT components (components have subscripts)
    def bold_repl(m):
        char = m.group(1)
        if char in ["u", "v", "w", "x", "y", "z", "A", "B", "C", "W", "X", "Y", "Z", "Q", "K", "V", "P"]:
            return f"\\mathbf{{{char}}}"
        return char

    # Match standalone single letters that are not already part of a LaTeX macro
    latex = re.sub(r'\b([a-zA-Z])\b', lambda m: bold_repl(m) if not m.group(0).startswith('\\') else m.group(0), latex)
    
    # Ellipses ... -> \dots
    latex = latex.replace("...", r"\dots")

    # Clean up math text phrasing
    latex = re.sub(r'\bfor\b', r'\\quad \\text{for} \\quad ', latex)
    latex = re.sub(r'\bwith\b', r'\\quad \\text{with} \\quad ', latex)

    # Clean up double bolding (e.g. \mathbf{\mathbf{x}} -> \mathbf{x})
    latex = re.sub(r'\\mathbf\{\\mathbf\{([^}]+)\}\}', r'\\mathbf{\1}', latex)

    return "$" + latex.strip() + "$"

def convert_chunk(chunk):
    # Match any backticked block that does not cross newlines
    pattern = r'`([^`\n]+)`'
    
    def repl(m):
        val = m.group(1).strip()
        
        # Check if this backticked block is indeed math:
        # 1. Contains a math symbol/greek letter/operator
        math_chars = "+-=*_^·×−Σλθ∇∂√≈≠≤≥→←αβεμστφωΔ²³⁴⁵/|<>~"
        if any(c in val for c in math_chars):
            # Check for coding keywords to avoid converting code
            if any(keyword in val for keyword in ["+=", "-=", "*=", "/=", "for ", "in ", "range", "print", "len(", "append", "return", "import"]):
                return m.group(0)
            # If it is a nested list assignment (like candidates = [[...]]), it is code syntax, not math
            if "[" in val and "]" in val and "=" in val and any(c in val for c in "0123456789") and val.count("[") > 1:
                return m.group(0)
            return to_latex(val)
            
        # 2. Contains any mathematical words
        if any(f"\\{w}" in val or w in val.split() for w in MATH_WORDS):
            if not any(k in val for k in ["import", "def ", "class ", "return"]):
                return to_latex(val)
                
        # 3. Is a single letter representing a variable (e.g. `x`, `y`, `w`, `θ`, `λ`)
        if len(val) == 1 and val.isalpha():
            if val not in ["a", "i", "n", "o"]: # skip common english words
                return to_latex(val)
                
        # 4. Is a single letter with a prime (like `x'`, `y'`) or subscripts (like `x_i`, `w_i`)
        if re.match(r'^[a-zA-Z]\'[a-zA-Z\']*$', val) or re.match(r'^[a-zA-Z]_[a-zA-Z0-9\-+]+$', val):
            return to_latex(val)
            
        # 5. Is a function call notation (like `f(x)`, `f(x, y)`, `f'(x)`, `df/dx`)
        if re.match(r'^[a-zA-Z]\'*\(.*\)$', val):
            return to_latex(val)

        return m.group(0)

    chunk = re.sub(pattern, repl, chunk)

    # Split by '$' to safely convert subscripts outside math blocks
    parts = chunk.split("$")
    for i in range(len(parts)):
        if i % 2 == 0:
            # Match pattern: var_subscript = value
            parts[i] = re.sub(r'\b([a-zA-Z]_[0-9ijkn])\s*=\s*(\([^)]+\)|\[[^\]]+\]|[0-9.\-]+)\b', lambda m: f"${m.group(1)} = {m.group(2)}$", parts[i])
            # Match standard lone subscripts
            parts[i] = re.sub(r'\b([a-zA-Z]_[0-9ijkn])\b', lambda m: f"${m.group(1)}$", parts[i])

    return "$".join(parts)

def process_file(filepath):
    print(f"Processing: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        original_content = f.read()

    # Global cleanup of double bolding (even outside backticks, in existing text)
    content = re.sub(r'\\mathbf\{\\mathbf\{([^}]+)\}\}', r'\\mathbf{\1}', original_content)
    content = re.sub(r'\\mathbf\{\\mathbf\{([^}]+)\}\}', r'\\mathbf{\1}', content)

    # Global cleanup of text phrasing spacing (for/with) inside math mode
    content = re.sub(r'(\\quad|\\qquad|\\\s|~)?\s*\\text\{for\}\s*(\\quad|\\qquad|\\\s|~)?', r'\\quad \\text{for} \\quad ', content)
    content = re.sub(r'(\\quad|\\qquad|\\\s|~)?\s*\\text\{with\}\s*(\\quad|\\qquad|\\\s|~)?', r'\\quad \\text{with} \\quad ', content)

    # Match blocks: either code blocks, math blocks, or normal text
    chunks = re.split(r'(```[\s\S]*?```|\$\$[\s\S]*?\$\$)', content)

    for i in range(len(chunks)):
        if i % 2 == 0:
            # Normal text chunk
            chunks[i] = convert_chunk(chunks[i])
        else:
            # This is a block chunk (either ```...``` or $$...$$)
            block = chunks[i]
            # If it is a plain monospace block code (```\n(content)```) containing math/equations,
            # convert it to a LaTeX block equation ($$...$$).
            if block.startswith("```\n") and block.endswith("```"):
                inner = block[4:-3].strip()
                # Determine if the block contains math/equations (e.g. contains sigma, transpose, vectors, matrix notation)
                math_identifiers = "+-=*_^·×−Σλθ∇∂√≈≠≤≥→←αβεμστφωΔ²³⁴⁵/|[]"
                if any(c in inner for c in math_identifiers) or any(w in inner for w in MATH_WORDS):
                    # Check that it's not a python code snippet
                    is_python = False
                    if any(k in inner for k in ["import ", "def ", "class ", "return ", "assert ", "print("]):
                        is_python = True
                    # Check for Python loop structures like 'for ... in ...' or 'if ... :'
                    if re.search(r'\bfor\s+\w+\s+in\b', inner) or re.search(r'\bif\s+[\w\s=!<>]+\s*:', inner):
                        is_python = True

                    if not is_python:
                        # Convert inner to LaTeX block math
                        latex_inner = to_latex(inner).strip("$")
                        chunks[i] = f"\n$$\n{latex_inner}\n$$\n"

    new_content = "".join(chunks)

    if new_content != original_content:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"Updated: {filepath}")
    else:
        print(f"No changes: {filepath}")

def main():
    for root, dirs, files in os.walk(ROOT_DIR):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        
        for file in files:
            if FILE_PATTERN.match(file):
                filepath = os.path.join(root, file)
                process_file(filepath)

if __name__ == "__main__":
    main()
