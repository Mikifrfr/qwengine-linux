"""Reference PLE n-gram row ids (Qwen4MoeTextNGramEmbedding), independent of the C++ code.

Used to cross-check tests/test_gguf.cpp's ngram_row_ids() expectations.
"""
import struct

MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
HEAD_OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                150002747]
HEAD_SIZES = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169,
              10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271,
              10000303, 10000339]
EOS = 248044


def s64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def row_ids(tokens, prev1=EOS, prev2=EOS):
    m0, m1, m2 = MULTIPLIERS
    rows = []
    for x in tokens:
        h1 = prev1
        h2 = EOS if prev1 == EOS else prev2
        mixed2 = s64(s64(x * m0) ^ s64(h1 * m1))
        mixed3 = s64(mixed2 ^ s64(h2 * m2))
        row = [(mixed2 % HEAD_SIZES[h]) + HEAD_OFFSETS[h] for h in range(8)]
        row += [(mixed3 % HEAD_SIZES[h]) + HEAD_OFFSETS[h] for h in range(8, 16)]
        rows.append(row)
        prev2, prev1 = prev1, x
    return rows


if __name__ == "__main__":
    for token, row in zip([100, 200, 300], row_ids([100, 200, 300])):
        print(token, row)
