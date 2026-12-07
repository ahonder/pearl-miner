# k68e: k68 + A matrisi 3 adim once uretilir (4 asamali A halkasi, 16 KB), bariyer iki 32-k adimda bir (tek ks'lerde).
# 3060 profili: bariyer beklemesi %3.4. Gorunurluk: adim t'nin A'si adim t-3'te (p==2 ikinci yari) yazilir, t-1'de okunur;
# arada en az bir tek adimin bariyeri var. Yuva t yeniden t+1'de yazilir; son okuma t-1'de -> arada t ya da t+1 tek.
import k68 as _k68


def _rep(s, old, new, c=1):
    assert s.count(old) == c, (old[:70], s.count(old))
    return s.replace(old, new)


def _k68e():
    s = _k68.K68
    s = _rep(s, "#define RG_OFF (AS_OFF + 2 * AST)", "#define RG_OFF (AS_OFF + 4 * AST)")
    s = _rep(s, "  {   // alt adim 0'in A'si (nonce ekli)\n    const unsigned iv = fsA[lane];\n",
             "  #pragma unroll 1\n  for (int s0 = 0; s0 < 3; ++s0) {   // alt adim 0..2'nin A'si (0'a nonce)\n"
             "    const unsigned iv = fsA[min(s0, K32 - 1) * 32 + lane];\n")
    s = _rep(s, "    if (bi == 0 && warp == 0 && lane < 4) {", "    if (s0 == 0 && bi == 0 && warp == 0 && lane < 4) {")
    s = _rep(s, "    *(uint4*)(ast + warp * 512 + lane * 16) = v;\n  }\n", "    *(uint4*)(ast + s0 * AST + warp * 512 + lane * 16) = v;\n  }\n  uint4 av;\n")
    s = _rep(s, "const unsigned iaC = fsA[(ks + 1) * 32 + lane], ibC", "const unsigned iaC = fsA[min(ks + 3, K32 - 1) * 32 + lane], ibC")
    s = _rep(s, "            *(uint4*)(ast + (bo ^ AST) + warp * 512 + lane * 16) = v;\n", "            av = v;\n")
    s = _rep(s, "        if (p == 2) __syncthreads();\n", "        if (p == 2 && (ks & 1)) __syncthreads();\n")
    s = _rep(s, "          if (p == 2) { const uint4 v = *(const uint4*)(ast + (bo ^ AST) + rb * 512 + lane * 16);",
             "          if (p == 2 && rb == 0) *(uint4*)(ast + ((ks + 3) & 3) * AST + warp * 512 + lane * 16) = av;\n"
             "          if (p == 2) { const uint4 v = *(const uint4*)(ast + ((ks + 1) & 3) * AST + rb * 512 + lane * 16);")
    s = _rep(s, "\nk68(", "\nk68e(")
    return s


K68E = _k68e()


def smem():
    return 16384 + 49152 + 4 * 4096 + 8 * 16 * 32 * 4
