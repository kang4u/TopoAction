"""Coding-rate accounting (design plan Sec. 3.5B, decision in 01 report Sec. 6).

R(pi_l) = R_len + sum_{k<=l} ceil(log2 |C_k|), with R_len = ceil(log2 L) for variable-depth codes and 0 for fixed
depth. The END token is the VLA-side realisation of R_len; it is counted in Average Tokens, never added to bits twice.
"""
import math
from typing import Sequence


def path_bits(depth: int, codebook_sizes: Sequence[int], variable_depth: bool) -> int:
    bits = sum(math.ceil(math.log2(k)) for k in codebook_sizes[:depth])
    if variable_depth and len(codebook_sizes) > 1:
        bits += math.ceil(math.log2(len(codebook_sizes)))
    return bits


def path_tokens(depth: int, variable_depth: bool) -> int:
    return depth + (1 if variable_depth else 0)  # END token only for variable-depth sequences
