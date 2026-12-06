"""Patch the official ChannelTokenFormer repo with a no-cross-channel ablation."""

import argparse
import re
from pathlib import Path

METHOD = '''    def build_attention_mask(self, B, n_heads, n_vars, L, num_patches_list, num_global_tokens=1, device='cuda'):
        # Ablation: allow attention only inside each channel (including its global tokens).
        # No token can attend to a token from another channel.
        num_tokens_list = [num_global_tokens + x for x in num_patches_list]
        mask = torch.ones((L, L), dtype=torch.bool, device=device)
        for q in range(n_vars):
            q0 = sum(num_tokens_list[:q])
            mask[q0:q0 + num_tokens_list[q], q0:q0 + num_tokens_list[q]] = False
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
    dst = pattern.sub(METHOD, src, count=1)
    no_cross_path.write_text(dst, encoding="utf-8")

    exp_path = repo / "exp" / "exp_basic.py"
    exp = exp_path.read_text(encoding="utf-8")
    old_imports = (
        "from models import ChannelTokenFormer_missing, TimeXer, TimeMixerPP, iTransformer, PatchTST, DLinear, CrossGNN, TimesNet \n"
        "from models import Hi_Patch, tPatchGNN, BiTGraph, ContiFormer, ChannelTokenFormer, DUET, FreTS, FITS, TimeFilter"
    )
    new_imports = (
        "from models import ChannelTokenFormer, ChannelTokenFormerNoCross, PatchTST, iTransformer, DLinear"
    )
    exp = exp.replace(old_imports, new_imports)
    if "ChannelTokenFormerNoCross" not in exp:
        exp = exp.replace(
            "from models import Hi_Patch, tPatchGNN, BiTGraph, ContiFormer, ChannelTokenFormer, DUET, FreTS, FITS, TimeFilter",
            new_imports,
        )
    dict_pattern = re.compile(r"        self\.model_dict = \{.*?\n        \}", flags=re.S)
    new_dict = """        self.model_dict = {
            'iTransformer': iTransformer,
            'PatchTST': PatchTST,
            'DLinear': DLinear,
            'ChannelTokenFormer': ChannelTokenFormer,
            'ChannelTokenFormerNoCross': ChannelTokenFormerNoCross,
        }"""
    exp = dict_pattern.sub(new_dict, exp, count=1)
    exp_path.write_text(exp, encoding="utf-8")

    exp_file = repo / "exp" / "exp_long_term_forecasting_practical.py"
    exp_src = exp_file.read_text(encoding="utf-8")
    if "self.sampling_rates = args.sampling_periods" not in exp_src:
        exp_src = exp_src.replace(
            "        self.sampling_periods = args.sampling_periods",
            "        self.sampling_periods = args.sampling_periods\n        self.sampling_rates = args.sampling_periods",
        )
        exp_file.write_text(exp_src, encoding="utf-8")

    sa_path = repo / "layers" / "SelfAttention_Family.py"
    sa = sa_path.read_text(encoding="utf-8")
    if "try:\n    from reformer_pytorch" not in sa:
        sa = sa.replace(
            "from reformer_pytorch import LSHSelfAttention",
            "try:\n    from reformer_pytorch import LSHSelfAttention\nexcept ImportError:\n    LSHSelfAttention = None",
        )
        sa_path.write_text(sa, encoding="utf-8")
    print(f"patched: {no_cross_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=str, default=".")
    args = parser.parse_args()
    patch(Path(args.repo).resolve())


if __name__ == "__main__":
    main()
