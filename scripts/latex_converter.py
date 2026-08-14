import re
import os

ROOT_DIR = "/Users/tan/dev/knowledge base/Machine Learning"
FILE_PATTERN = re.compile(r".*\.md$")
EXCLUDE_DIRS = {".git", ".agents", ".claude", ".codex", "venv", "node_modules", "graphify-out", ".pytest_cache", "docs"}

def to_latex(expr):
    # Strip backticks
    expr = expr.strip("`")
    
    # Check if it looks like code, not math
    if any(keyword in expr for keyword in ["print(", "def ", "import ", "class ", "return ", "numpy", "np.", "torch.", "plt.", "fig.", "ax.", "os.", "sys.", "open("]):
        return "`" + expr + "`"
    
    # Specific common terms replacements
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

    # General replacements using regex
    latex = expr
    
    # Sub-expressions replacements
    latex = latex.replace("QKᵀ", r"\mathbf{Q}\mathbf{K}^T")
    latex = latex.replace("QK^T", r"\mathbf{Q}\mathbf{K}^T")
    latex = latex.replace("d_model", r"d_{\text{model}}")
    latex = latex.replace("d_ff", r"d_{\text{ff}}")
    latex = latex.replace("FFN(x)", r"\text{FFN}(\mathbf{x})")
    latex = latex.replace("xW_enc", r"\mathbf{x}\mathbf{W}_{\text{enc}}")
    latex = latex.replace("W_xh", r"\mathbf{W}_{xh}")
    latex = latex.replace("W_hh", r"\mathbf{W}_{hh}")
    latex = latex.replace("b_h", r"\mathbf{b}_h")
    latex = latex.replace("W_1", r"\mathbf{W}_1")
    latex = latex.replace("W_2", r"\mathbf{W}_2")
    latex = latex.replace("b_1", r"\mathbf{b}_1")
    latex = latex.replace("b_2", r"\mathbf{b}_2")
    
    # Subscripts like x_i -> x_i, W_xh -> W_{xh}
    latex = re.sub(r'([a-zA-Z]+)_([a-zA-Z0-9]+)', lambda m: f"{m.group(1)}_{{{m.group(2)}}}" if len(m.group(2)) > 1 else f"{m.group(1)}_{m.group(2)}", latex)
    
    # Operators (with trailing spaces to prevent KaTeX undefined control sequences when followed by letters)
    latex = latex.replace("·", r"\cdot ")
    latex = latex.replace("×", r"\times ")
    latex = latex.replace("−", "-")
    latex = latex.replace("≈", r"\approx ")
    latex = latex.replace("≠", r"\neq ")
    latex = latex.replace("≤", r"\leq ")
    latex = latex.replace("≥", r"\geq ")
    latex = latex.replace("→", r"\rightarrow ")
    
    # Greek letters (with trailing spaces)
    greek = {
        "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\epsilon ",
        "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ", "ι": r"\iota ", "κ": r"\kappa ",
        "λ": r"\lambda ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ", "π": r"\pi ",
        "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "υ": r"\upsilon ", "φ": r"\phi ",
        "χ": r"\chi ", "ψ": r"\psi ", "ω": r"\omega ", "Σ": r"\sum ", "∏": r"\prod ",
        "∇": r"\nabla ", "∂": r"\partial ", "ᾱ": r"\bar{\alpha} "
    }
    for char, lat in greek.items():
        latex = latex.replace(char, lat)

    # Square roots
    latex = re.sub(r'√\(([^)]+)\)', lambda m: f"\\sqrt{{{m.group(1)}}} ", latex)
    latex = re.sub(r'√([a-zA-Z0-9_]+)', lambda m: f"\\sqrt{{{m.group(1)}}} ", latex)
    latex = latex.replace("√", r"\sqrt ")

    # Functions - using lambdas to protect backslashes (with trailing spaces)
    latex = re.sub(r'\btanh\b', lambda m: r'\tanh ', latex)
    latex = re.sub(r'\bsigmoid\b', lambda m: r'\text{sigmoid} ', latex)
    latex = re.sub(r'\brelu\b', lambda m: r'\text{ReLU} ', latex)
    latex = re.sub(r'\bReLU\b', lambda m: r'\text{ReLU} ', latex)
    latex = re.sub(r'\bsoftmax\b', lambda m: r'\text{softmax} ', latex)
    latex = re.sub(r'\bsqrt\b', lambda m: r'\sqrt ', latex)
    latex = re.sub(r'\blog\b', lambda m: r'\log ', latex)
    latex = re.sub(r'\bexp\b', lambda m: r'\exp ', latex)

    # Double check for bolding variables - using lambdas
    latex = re.sub(r'\b([A-Z])\b', lambda m: f"\\mathbf{{{m.group(1)}}}", latex)
    latex = re.sub(r'\b([u-z])\b', lambda m: f"\\mathbf{{{m.group(1)}}}", latex)
    
    return "$" + latex + "$"

def convert_chunk(chunk):
    # Match any backticked block that does not cross newlines
    pattern = r'`([^`\n]+)`'
    
    def repl(m):
        val = m.group(1)
        # Check if this backticked block is indeed math:
        # It must contain at least one math character/operator/greek letter/subscript/sqrt/function
        math_chars = "+-=*_^·×−Σλθ∇∂√≈≠≤≥→αβεμσ"
        math_words = ["\\alpha", "\\beta", "sigmoid", "tanh", "relu", "softmax", "sqrt", "log", "exp"]
        if any(c in val for c in math_chars) or any(w in val for w in math_words):
            # Check for coding keywords to avoid converting code
            if any(keyword in val for keyword in ["+=", "-=", "*=", "/=", "for ", "in ", "range", "print", "len(", "append", "return"]):
                return m.group(0)
            if re.match(r'^[a-zA-Z]+\s*=\s*[0-9]+(\.[0-9]+)?$', val):
                return m.group(0)
            return to_latex(val)
        return m.group(0)

    chunk = re.sub(pattern, repl, chunk)

    # Now split the chunk by '$' to safely convert subscripts outside math blocks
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
        content = f.read()

    chunks = re.split(r'(```[\s\S]*?```|\$\$[\s\S]*?\$\$)', content)

    for i in range(len(chunks)):
        if i % 2 == 0:
            chunks[i] = convert_chunk(chunks[i])

    new_content = "".join(chunks)

    if new_content != content:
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
