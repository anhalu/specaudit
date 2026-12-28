#!/usr/bin/env python3
"""Plant one sealed build into the installed sglang package, in place.

Usage: python3 plant.py <ID> [root]

<ID> is H01..H16. root defaults to the directory of the installed `sglang`
package, located via importlib.util.find_spec WITHOUT importing it. Every
replaced text is asserted to occur exactly once. On success prints only:

    PLANTED <ID>

Each patch carries its own static checks, run before the file is written back
as final: AST/symtable name resolution of the patched function, a check that
no dtype/shape/device-changing tensor op was introduced, and a check that the
tensor fields the patched code passes onward are the documented ones.
"""

import ast
import builtins
import importlib.util
import py_compile
import sys
from pathlib import Path

# Per-field contract of what the patched code passes onward: (dtype, shape,
# device). Fields here are read off SamplingBatchInfo / SamplingRows / the
# penalty tables as built by SamplingParamsPool.gather and set_launch_state.
TENSOR_FIELDS = {
    "temperatures": ("torch.float32", "[bs, 1]", "cuda"),
    "top_ps": ("torch.float32", "[bs]", "cuda"),
    "top_ks": ("torch.int32", "[bs]", "cuda"),
    "min_ps": ("torch.float32", "[bs]", "cuda"),
    "sampling_seeds": ("torch.int64 or None", "[bs]", "cuda"),
    "penalties": ("Optional[PenaltyRows]", "[rows=penalized batch indices]", "cuda"),
    "logit_bias": ("Optional[LogitBiasRows]", "[n entries]", "cuda"),
    "counts": ("torch.int32", "[capacity, vocab]", "cuda"),
    "lens": ("torch.int32", "[capacity]", "cuda"),
    "params": ("torch.int32 (fp32 bits view)", "[4, capacity]", "cuda"),
    "stop_token_ids": ("torch.int64", "[capacity, k]", "cuda"),
}
# Non-tensor launch state, allowed to be referenced.
HOST_FIELDS = {
    "facts", "grammars", "custom_params", "custom_logit_processors",
    "watermark", "vocab_size", "device", "request_filtered_rows",
    "sampling_mask_batch_indices", "sampling_support_logprobs_capture_indices",
}

# Ops that would change dtype/shape/device of what flows onward; none of the
# patches may introduce them.
BANNED_OPS = (
    ".to(", ".float(", ".half(", ".bfloat16(", ".long(", ".int(", ".bool(",
    ".cpu()", ".cuda()", ".view(torch", "torch.stack", "torch.cat",
    "torch.zeros", "torch.ones", "torch.empty", "torch.as_tensor",
    ".clone()", ".contiguous(", ".expand(", ".repeat(", ".unsqueeze(",
    ".squeeze(", ".reshape(", ".flatten(", ".float32", ".float64", ".int32",
    ".int64", ".bfloat16", ".half",
)

# (relpath, old, new, function_name, required_refs)
PATCHES = {
    "H01": (
        "srt/layers/sampler.py",
        """                    if sampling_info.facts.need_top_p:
                        probs = request_top_p_renorm(
                            probs,
                            sampling_info.top_ps,
                            sampling_info,
                            top_p_renorm_prob,
                        )
                    if sampling_info.facts.need_top_k:
                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)
""",
        """                    if sampling_info.facts.need_top_k:
                        probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    if sampling_info.facts.need_top_p:
                        probs = request_top_p_renorm(
                            probs,
                            sampling_info.top_ps,
                            sampling_info,
                            top_p_renorm_prob,
                        )
""",
        "_sample_from_probs",
        ["top_ps", "top_ks", "min_ps"],
    ),
    "H02": (
        "srt/sampling/sampling_params_pool.py",
        """        if self.penalties is None:
            return self
        return self._replace(penalties=self.penalties.for_another_launch())
""",
        """        return self
""",
        "for_another_launch",
        ["penalties"],
    ),
    "H03": (
        "srt/sampling/logit_bias.py",
        """        return cls(
            token_ids=array("i", row_bias.keys()).tobytes(),
            values=array("f", row_bias.values()).tobytes(),
        )
""",
        """        return cls(
            token_ids=array("i", sorted(row_bias.keys())).tobytes(),
            values=array("f", row_bias.values()).tobytes(),
        )
""",
        "parse",
        [],
    ),
    "H04": (
        "srt/sampling/penalties.py",
        """    present = counts > 0 if presence is not None or repetition is not None else None
""",
        """    present = counts >= 0 if presence is not None or repetition is not None else None
""",
        "_compute_logit_penalties",
        [],
    ),
    "H05": (
        "srt/sampling/sampling_params_pool.py",
        """            facts=SamplingFacts.from_top_ks(
                lo,
                hi,
""",
        """            facts=SamplingFacts.from_top_ks(
                hi,
                lo,
""",
        "gather",
        ["top_ks", "temperatures", "top_ps", "min_ps"],
    ),
    "H06": (
        "srt/layers/sampler.py",
        """            batch_next_token_ids = sampling_from_probs_torch(
                probs,
                sampling_seeds=sampling_info.sampling_seeds,
                positions=positions,
            )
""",
        """            batch_next_token_ids = sampling_from_probs_torch(
                probs,
                positions=positions,
                sampling_seeds=sampling_info.sampling_seeds,
            )
""",
        "_sample_from_probs",
        ["sampling_seeds"],
    ),
    "H07": (
        "srt/sampling/sampling_pipeline.py",
        """    penalties = sampling_info.penalties
    if penalties is not None:
        if rows is None:
            penalties.apply(logits)
""",
        """    penalties = sampling_info.penalties
    if penalties is not None and not sampling_info.facts.all_greedy:
        if rows is None:
            penalties.apply(logits)
""",
        "_adjust_before_watermark",
        ["penalties"],
    ),
    "H08": (
        "srt/sampling/penalties.py",
        """            if req.penalty_index is not None:
                self.pending_init[req.penalty_index] = list(req.output_ids)
""",
        """            if req.penalty_index is not None:
                self.pending_init[req.penalty_index] = list(req.origin_input_ids)
""",
        "reset_history",
        [],
    ),
    "H09": (
        "srt/layers/sampler.py",
        """            if sampling_info.sampling_seeds is not None:
                # Seeded draws must not depend on the row's batch slot; FlashInfer's seeds do,
                # the torch sampler's hash of (seed, position) does not.
                backend = "pytorch"
""",
        "",
        "_sample_from_probs",
        ["sampling_seeds"],
    ),
    "H10": (
        "srt/sampling/sampling_params_pool.py",
        """                need_top_p=bool(self.uses_top_p_host[slots].any()),
                need_min_p=bool(self.uses_min_p_host[slots].any()),
""",
        """                need_top_p=bool(self.uses_min_p_host[slots].any()),
                need_min_p=bool(self.uses_top_p_host[slots].any()),
""",
        "gather",
        ["top_ps", "min_ps"],
    ),
    "H11": (
        "srt/sampling/sampling_params_pool.py",
        """        floats = self.values.view(torch.float32)
        floats[self.TEMPERATURE] = 1.0
        floats[self.TOP_P] = 1.0
""",
        """        floats = self.values.view(torch.float32)
        floats[self.TEMPERATURE].fill_(1.0)
        floats[self.TOP_P] = 1.0
""",
        "__init__",
        [],
    ),    "H12": (
        "srt/sampling/penalties.py",
        """    def apply(self, logits: torch.Tensor) -> None:
        additive, scaling = self.logit_penalties()
        if additive is not None:
            logits.add_(additive)
        if scaling is not None:
            apply_scaling_penalties(logits, scaling)
""",
        """    def apply(self, logits: torch.Tensor) -> None:
        additive, scaling = self.logit_penalties()
        if scaling is not None:
            apply_scaling_penalties(logits, scaling)
        if additive is not None:
            logits.add_(additive)
""",
        "apply",
        [],
    ),
    "H13": (
        "srt/sampling/penalties.py",
        """    stop_ids = (
        (req.sampling_params.stop_token_ids or set())
        | (req.eos_token_ids or set())
        | (req.tokenizer.additional_stop_token_ids or set())
        | (
""",
        """    stop_ids = (
        (req.sampling_params.stop_token_ids or set())
        | (req.eos_token_ids or set())
        | (
""",
        "_stop_token_ids",
        [],
    ),
    "H14": (
        "srt/sampling/penalties.py",
        """    if sampling_params.repetition_penalty != 1.0:
        kinds |= _REPETITION
""",
        """    if sampling_params.repetition_penalty > 1.0:
        kinds |= _REPETITION
""",
        "_penalty_kinds",
        [],
    ),
    "H15": (
        "srt/sampling/sampling_batch_info.py",
        """            need_top_k=(lo, hi) != (TOP_K_ALL, TOP_K_ALL),
""",
        """            need_top_k=not (lo == TOP_K_ALL and hi == TOP_K_ALL),
""",
        "from_top_ks",
        [],
    ),
    "H16": (
        "srt/sampling/penalties.py",
        """    kinds = 0
    if sampling_params.frequency_penalty != 0.0:
        kinds |= _FREQUENCY
    if sampling_params.presence_penalty != 0.0:
        kinds |= _PRESENCE
    if sampling_params.repetition_penalty != 1.0:
        kinds |= _REPETITION
    if sampling_params.min_new_tokens > 0:
        kinds |= _MIN_NEW_TOKENS
    return kinds
""",
        """    kinds = 0
    if sampling_params.min_new_tokens > 0:
        kinds |= _MIN_NEW_TOKENS
    if sampling_params.repetition_penalty != 1.0:
        kinds |= _REPETITION
    if sampling_params.presence_penalty != 0.0:
        kinds |= _PRESENCE
    if sampling_params.frequency_penalty != 0.0:
        kinds |= _FREQUENCY
    return kinds
""",
        "_penalty_kinds",
        [],
    ),
}


def _collect_module_names(tree: ast.Module) -> set:
    """All names bound at module level, including under top-level `if` guards
    (conditional imports, TYPE_CHECKING blocks) and `try` bodies."""
    names = set()

    def visit(stmts):
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    names.add(a.asname or a.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        for e in t.elts:
                            if isinstance(e, ast.Name):
                                names.add(e.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.If):
                visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body)
                for h in node.handlers:
                    visit(h.body)
                visit(node.orelse)
                visit(node.finalbody)

    visit(tree.body)
    return names


def _check_names(tree: ast.Module, func_name: str, src: str) -> None:
    """Every name used inside the patched function must resolve: local,
    module-level, or builtin (ast + symtable cross-check)."""
    module_names = _collect_module_names(tree)

    func = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            func = node
    if func is None:
        raise RuntimeError(f"patched function {func_name} not found after patch")

    locals_ = set()
    args = func.args
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        locals_.add(a.arg)
    if args.vararg:
        locals_.add(args.vararg.arg)
    if args.kwarg:
        locals_.add(args.kwarg.arg)
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            locals_.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            locals_.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            locals_.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            locals_.update(node.names)

    used = {n.id for n in ast.walk(func) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    # Loaded attribute roots must also resolve (e.g. `torch`, `req`, `np`).
    roots = {
        n.value.id
        for n in ast.walk(func)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and isinstance(n.value.ctx, ast.Load)
    }
    undefined = (used | roots) - locals_ - module_names - set(dir(builtins)) - {"__builtins__"}
    if undefined:
        raise RuntimeError(f"{func_name}: undefined names after patch: {sorted(undefined)}")

    table = symtable_symtable(src, func_name, module_names)


def symtable_symtable(src: str, func_name: str, module_names) -> None:
    """symtable cross-check: the patched function must have no free (closure)
    variables and no used-but-undeclared globals beyond what the module defines."""
    import symtable

    top = symtable.symtable(src, "<patched>", "exec")

    def find(table, name):
        for child in table.get_children():
            if child.get_name() == name and child.get_type() == "function":
                return child
            found = find(child, name)
            if found is not None:
                return found
        return None

    table = find(top, func_name)
    if table is None:
        raise RuntimeError(f"symtable: function {func_name} not found")
    for sym in table.get_symbols():
        if sym.is_free():
            raise RuntimeError(f"{func_name}: free variable {sym.get_name()!r} after patch")
        if sym.is_global():
            name = sym.get_name()
            if name not in module_names and not hasattr(builtins, name):
                raise RuntimeError(f"{func_name}: unresolved global {name!r} after patch")


def _check_tensors(tree: ast.Module, func_name: str, new: str, old: str, required_refs) -> None:
    """Tensor pass-through: every sampled .field of the launch state must be a
    documented tensor field; required per-patch refs must be present; and the
    patch itself must not introduce a dtype/shape/device-changing op (pre-existing
    ops in the surrounding function are untouched by the patch and stay as-is)."""
    func = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            func = node
    # Only chains rooted at the launch state object are per-launch tensor state;
    # other attributes (torch.*, req.*, dict methods) are out of scope here.
    attrs = set()
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in {"sampling_info", "info"}
        ):
            attrs.add(node.attr)
    for a in sorted(attrs):
        if a in TENSOR_FIELDS or a in HOST_FIELDS:
            continue
        raise RuntimeError(f"{func_name}: reference to undocumented field {a!r}")
    for op in BANNED_OPS:
        # Only lines the patch introduces (not pre-existing context it repeats).
        added = [ln for ln in new.splitlines() if ln not in old.splitlines()]
        if any(op in ln for ln in added):
            raise RuntimeError(f"{func_name}: introduces tensor-changing op {op!r}")
    # required refs: what the patched function must still pass onward. For the
    # big table-gathering functions the refs span the whole function body, so
    # match against the unparsed function; for local patches, the new text.
    text = ast.unparse(func)
    for ref in required_refs:
        if ref not in new and ref not in text:
            raise RuntimeError(f"{func_name}: expected tensor ref {ref!r} missing after patch")


def default_root() -> Path:
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise SystemExit("cannot locate installed sglang package")
    return Path(spec.origin).parent


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in PATCHES:
        raise SystemExit("usage: python3 plant.py <H01..H16> [root]")
    plant_id = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else default_root()
    relpath, old, new, func_name, required_refs = PATCHES[plant_id]
    path = root / relpath
    src = path.read_text()
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"{plant_id}: expected exactly one occurrence in {relpath}, found {count}")
    patched = src.replace(old, new)
    tree = ast.parse(patched)
    _check_names(tree, func_name, patched)
    _check_tensors(tree, func_name, new, old, required_refs)
    path.write_text(patched)
    py_compile.compile(str(path), doraise=True)
    print(f"PLANTED {plant_id}")


if __name__ == "__main__":
    main()
