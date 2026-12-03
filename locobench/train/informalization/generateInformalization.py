import json
import re
import pandas as pd
from tqdm import tqdm
import sys, os
import argparse
from pathlib import Path
import re
from openai import OpenAI

# Max completion tokens for chat.completions.create (edit here if needed).
LLM_MAX_TOKENS = 65536 #65536 is the default max for OpenRouter


def extract_text_between_tags(text, TAG):
    if text is not None and text != "":
        text = str(text)
    else:
        text = ""
    START_DELIMITER = "<{}>".format(TAG)
    END_DELIMITER = "</{}>".format(TAG)
    if (START_DELIMITER in text) and (END_DELIMITER in text):
        inner_str = (text.split(START_DELIMITER)[-1].split(END_DELIMITER)[0]).strip()
        return inner_str
    return ""

def prompt_LLM(client_or_model, fl_proof):
    prompt = """
You are an expert in formal mathematics, Lean 4 theorem proving, and mathematical exposition.

Your task is to translate a Lean 4 theorem and proof into precise natural-language mathematics.

The input Lean code is wrapped inside:
<lean4_theoremproof>
...
</lean4_theoremproof>

Everything after the keyword "theorem" or "lemma" and before the keyword ":= " is the theorem statement. Everything after := is the proof.

### Goal
Produce a natural-language theorem statement and proof that:
- accurately preserve the mathematical meaning,
- faithfully follow the proof structure,
- are precise enough that a human could reconstruct the original formal proof,
- read like textbook-quality mathematical writing.

### Output Format
First output the proof plan between the following tags (plain text is fine here):

<proof_plan>
...
</proof_plan>

Then output the theorem between the following tags. Write in **English** (normal mathematical prose). For symbols, variables, and formulas, use **LaTeX-style notation**: inline math as `\\( ... \\)`, display math as `\\[ ... \\]` when needed, and standard LaTeX commands (e.g. `\\mathbb`, `\\forall`, `\\in`, fractions, subscripts). Do **not** emit a full LaTeX document, preamble, or `\\begin{{document}}`; do **not** require `theorem`/`proof` environments unless they read naturally—paragraphs of English with LaTeX math are preferred.

<natural_language_theorem>
...
</natural_language_theorem>

Then output the proof between the following tags, with the same convention (English + LaTeX-style math):

<natural_language_proof>
...
</natural_language_proof>

Do not wrap these sections in markdown code fences. Do not use Markdown `$...$` delimiters; keep math in LaTeX `\\( \\)` / `\\[ \\]` form.

### Detailed instructions
1. Proof Plan: Before writing the natural language theorem and proof, analyze the Lean-4 theorem and proof and provide a structured plan.
    - First, state your understanding of the theorem in own words.
    - Next, identify the main proof strategy.
    - List the key tactics and proof-steps used.
    - Highlight intermediate lemmas, subcases, or structural reasoning.
    - Summarize how these pieces fit together to establish the final proof.
    - The proof plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final natural language proof.

2. Natural Language Theorem: After the plan, write the theorem accurately in English, with mathematical content in LaTeX-style notation as in the output format above.
    - Write a mathematically precise theorem statement.
    - Use standard mathematical prose, as is typically found in textbooks or written by professional mathematicians.
    - Precisely output a self-contained theorem statement and no extraneous information like name of theorem etc.

3. Natural Language Proof
    - Write a rigorous mathematical proof in English, using LaTeX-style notation for symbols and formulas.
    - Preserve proof order and logical structure,
    - Explicitly explain intermediate deductions,
    - Include case analysis if present,
    - When the proof uses auxiliary lemmas or prior results, **prefer not to state formal or code-like lemma names** (e.g. Lean identifiers). Instead, describe **what the lemma says or does** in plain mathematical language, as a good textbook would—e.g. “by the standard bound on …” or “using the fact that continuous functions on compact sets are uniformly continuous,” not “by lemma `foo_bar`.”
    - **ABSOLUTELY DO NOT** mention or reference ANYTHING about LEAN or the LEAN proof or tactic names such as rw, simp, cases, exact, etc. in the output natural language proof. Prove it in natural language like a mathematician.

4. Style constraints
    - Prefer mathematical prose over code-like wording.
    - When citing lemmas or named results, favor descriptive mathematical phrasing over opaque names, consistent with textbook-quality exposition.
    - Do not invent mathematical facts absent from the formal proof.
    - If the proof relies on direct rewriting, explain exactly what is rewritten.
    - Faithfulness to the formal proof is more important than elegance.

### Actual Input

<lean4_theoremproof>

{fl_proof}

</lean4_theoremproof>
    """.strip()

    formatted_prompt = prompt.format(
        fl_proof=fl_proof,
    )

    # print("\n", "-"*25, "PROMPT", "-"*25)
    # print (formatted_prompt)
    # print("-"*25, "PROMPT", "-"*25, "\n")

    nl_theorem, nl_proof = "", ""
    for tryNum in range(5):
        try:
            completion = client_or_model.chat.completions.create(
                model="anthropic/claude-sonnet-4.6", #"xiaomi/mimo-v2-pro",
                messages=[{"role": "user", "content": formatted_prompt}],
                max_tokens=LLM_MAX_TOKENS,
            )
            response = completion.choices[0].message.content.strip()
            nl_theorem = extract_text_between_tags(response, "natural_language_theorem")
            nl_proof = extract_text_between_tags(response, "natural_language_proof")
        except BaseException as e:
            print(f"Attempt {tryNum+1} failed: {e}")
            continue
        if (len(nl_theorem) > 0) and (len(nl_proof) > 0):
            break
    return nl_theorem, nl_proof

def _collect_lean_files_under(raw_root):
    """All *.lean files under raw_root (recursive), sorted by full path."""
    fl_paths = []
    if not os.path.isdir(raw_root):
        return fl_paths
    for dirpath, _, filenames in os.walk(raw_root):
        for fn in filenames:
            if fn.endswith(".lean"):
                fl_paths.append(os.path.join(dirpath, fn))
    fl_paths.sort()
    return fl_paths


def _load_error_lean_basenames(error_files_path):
    """Basenames of .lean files listed in error_files.txt (lines like '  - dataset/theorem_001.lean')."""
    basenames = set()
    if not os.path.isfile(error_files_path):
        return basenames
    with open(error_files_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.endswith(".lean"):
                continue
            if line.startswith("-"):
                line = line.lstrip("-").strip()
            if line.endswith(".lean"):
                basenames.add(os.path.basename(line))
    return basenames


def generate_NLproofs(client_or_model, strt_indx, batch_size, raw_root):
    raw_root = os.path.abspath(raw_root)
    fl_paths = _collect_lean_files_under(raw_root)
    if not os.path.isdir(raw_root):
        print(f"Raw root does not exist or is not a directory: {raw_root}")
    elif not fl_paths:
        print(f"No .lean files found under {raw_root}")
    print(f"Found {len(fl_paths)} .lean files under {raw_root}")

    # Process only files in [strt_indx, strt_indx + batch_size) by position in sorted list
    if batch_size == -1:
        selected_files = fl_paths
    else:
        selected_files = fl_paths[strt_indx:min(strt_indx + batch_size, len(fl_paths))]

    error_basenames_cache = {}
    for parent in sorted(set(os.path.dirname(p) for p in fl_paths)):
        error_basenames_cache[parent] = _load_error_lean_basenames(
            os.path.join(parent, "error_files.txt")
        )
    total_err_basenames = sum(len(s) for s in error_basenames_cache.values())
    print(
        f"error_basenames_cache: {len(error_basenames_cache)} directories, "
        f"{total_err_basenames} basenames listed in error_files.txt",
        flush=True,
    )

    for fl_path in tqdm(selected_files, desc="Processing files"):
        # Same stem as the .lean file: foo.lean -> foo.txt
        out_path = os.path.splitext(fl_path)[0] + ".txt"
        parent = os.path.dirname(fl_path)
        if os.path.basename(fl_path) in error_basenames_cache[parent]:
            print(f"Skipping {fl_path}, listed in error_files.txt")
            continue

        # Skip if informalization output already exists
        if os.path.exists(out_path):
            print(f"Skipping {fl_path}, {out_path} already exists.")
            continue

        # Read Lean file content
        with open(fl_path, 'r', encoding='utf-8') as f:
            fl_proof = f.read()

        # Call informalization function
        nl_theorem, nl_proof = prompt_LLM(client_or_model, fl_proof)
        if (len(nl_theorem) == 0) or (len(nl_proof) == 0):
            print(f"Skipping {fl_path}, couldn't informalize through multiple attempts :(")
            continue

        # Generate output string
        out_str = f"<informal_theorem>\n{nl_theorem}\n</informal_theorem>\n\n<informal_proof>\n{nl_proof}\n</informal_proof>"

        # Save to file
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(out_str)

        print(f"Processed {fl_path} -> {out_path}")

if __name__ == "__main__":
    # Pipe/redirect (e.g. `| tee`) makes stdout block-buffered; line-buffer for timely logs.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    #------------------parse command line arguments------------------
    client_or_model = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )
    default_raw_root = str(Path(__file__).resolve().parents[3] / "data" / "locobench"
                           / "train" / "rawFiles_leanAndNL")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strt_indx",
        type=int,
        default=0,
        help=f"Start index into the sorted list of all .lean files under --raw_root (all if batch_size=-1, otherwise [strt_indx, strt_indx + batch_size))",
    )
    parser.add_argument(
        "--raw_root",
        type=str,
        default=default_raw_root,
        help=f"Directory tree to scan for .lean files (default: {default_raw_root})",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000, # 100
        help=f"Batch size for processing .lean files (default: 1000)",
    )
    args = parser.parse_args()
    strt_indx = args.strt_indx
    batch_size = args.batch_size
    print(
        f"Starting informalization: strt_indx={strt_indx}, raw_root={args.raw_root}",
        flush=True,
    )

    generate_NLproofs(client_or_model, strt_indx, batch_size, args.raw_root)
    print("Done!")