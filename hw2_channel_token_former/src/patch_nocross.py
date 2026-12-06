"""Patch the official ChannelTokenFormer repo for the HW2 ablations."""

import argparse
import re
from pathlib import Path

METHOD = '''    def build_attention_mask(self, B, n_heads, n_vars, L, num_patches_list, num_global_tokens=1, device='cuda'):
        # Original ChannelTokenFormer mask, with ONE ablation:
        # cross-channel communication between global tokens is blocked.
        # Within-channel local/global structure is exactly the original one.
        num_tokens_list = [num_global_tokens + x for x in num_patches_list]
        mask = torch.ones((L, L), dtype=torch.bool, device=device)
        for q in range(n_vars):
            curr_q = sum(num_tokens_list[:q])
            for k in range(n_vars):
                curr_k = sum(num_tokens_list[:k])
                if k == q:
                    mask[curr_q:curr_q + num_tokens_list[q],
                         curr_k:curr_k + num_patches_list[k]] = False
                else:
                    for i in range(num_global_tokens):
                        mask[curr_q + num_patches_list[q] + i,
                             curr_k + num_patches_list[k] + i] = False
        # ablation: remove the cross-channel global-token edges
        for q in range(n_vars):
            q0 = sum(num_tokens_list[:q]) + num_patches_list[q]
            for k in range(n_vars):
                if k == q:
                    continue
                k0 = sum(num_tokens_list[:k]) + num_patches_list[k]
                for i in range(num_global_tokens):
                    mask[q0 + i, k0 + i] = True
        mask = mask.repeat(B, n_heads, 1, 1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask, num_tokens_list
'''


def patch(repo: Path):
    model_path = repo / "models" / "ChannelTokenFormer.py"
    no_cross_path = repo / "models" / "ChannelTokenFormerNoCross.py"
    src = model_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"    def build_attention_mask\(.*?\n        return mask, num_tokens_list\n",
        flags=re.S,
    )
    if len(pattern.findall(src)) != 1:
        raise RuntimeError("could not uniquely locate build_attention_mask")
    no_cross_path.write_text(pattern.sub(METHOD, src, count=1), encoding="utf-8")

    exp_path = repo / "exp" / "exp_basic.py"
    exp = exp_path.read_text(encoding="utf-8")
    new_imports = ("from models import ChannelTokenFormer, ChannelTokenFormerNoCross, "
                   "ChannelTokenFormer_missing, PatchTST, iTransformer, DLinear")
    exp = re.sub(
        r"from models import ChannelTokenFormer_missing.*?\nfrom models import Hi_Patch.*?\n",
        new_imports + "\n", exp, flags=re.S)
    if "ChannelTokenFormerNoCross" not in exp:
        exp = exp.replace(
            "from models import Hi_Patch, tPatchGNN, BiTGraph, ContiFormer, ChannelTokenFormer, DUET, FreTS, FITS, TimeFilter",
            new_imports)
    new_dict = """        self.model_dict = {
            'iTransformer': iTransformer,
            'PatchTST': PatchTST,
            'DLinear': DLinear,
            'ChannelTokenFormer': ChannelTokenFormer,
            'ChannelTokenFormerNoCross': ChannelTokenFormerNoCross,
            'ChannelTokenFormer_missing': ChannelTokenFormer_missing,
        }"""
    exp = re.sub(r"        self\.model_dict = \{.*?\n        \}", new_dict, exp, count=1, flags=re.S)
    exp_path.write_text(exp, encoding="utf-8")

    exp_file = repo / "exp" / "exp_long_term_forecasting_practical.py"
    exp_src = exp_file.read_text(encoding="utf-8")
    if "self.sampling_rates = args.sampling_periods" not in exp_src:
        exp_src = exp_src.replace(
            "        self.sampling_periods = args.sampling_periods",
            "        self.sampling_periods = args.sampling_periods\n        self.sampling_rates = args.sampling_periods")
        exp_file.write_text(exp_src, encoding="utf-8")

    sa_path = repo / "layers" / "SelfAttention_Family.py"
    sa = sa_path.read_text(encoding="utf-8")
    if "try:\n    from reformer_pytorch" not in sa:
        sa = sa.replace(
            "from reformer_pytorch import LSHSelfAttention",
            "try:\n    from reformer_pytorch import LSHSelfAttention\nexcept ImportError:\n    LSHSelfAttention = None")
        sa_path.write_text(sa, encoding="utf-8")

    run_path = repo / "run.py"
    run = run_path.read_text(encoding="utf-8")
    if "TRAINABLE_PARAMS" not in run:
        pat = re.compile(r"(\s*)exp = Exp\(args\)  # set experiments")
        repl = (r'\1exp = Exp(args)  # set experiments\n'
                r'\1print(f"TRAINABLE_PARAMS {sum(p.numel() for p in exp.model.parameters() if p.requires_grad)}", flush=True)')
        run = pat.sub(repl, run)
        run_path.write_text(run, encoding="utf-8")
    print(f"patched: {no_cross_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=str, default=".")
    args = parser.parse_args()
    patch(Path(args.repo).resolve())


if __name__ == "__main__":
    main()
