#!/usr/bin/env python3
"""Parse getfem cubature/*.IM rules, expand symmetry orbits, verify monomial
exactness in the normalization embedded into cubature_reference.h, and emit
paste-ready C++ blocks (written to /tmp/kilo/cpp_order6_blocks.txt).

Conventions verified here:
  TRIANGLE_6   12 pts  unit triangle (x,y); getfem weights as-is (sum 1/2)
  TETRA_6      24 pts  unit tetrahedron; weights as-is (sum 1/6)
  TETRA_5      15 pts  corrected orbit assembly (c/d swap fix), record only
  HEXAHEDRON_9 58 pts  .IM on [0,1]^3 (weights sum 1) -> mapped x->2x-1,
                       weights as-is; code multiplies by ref_vol = 8
  PRISM_6      48 pts  tensor IM_TRIANGLE(6) x 4-pt Gauss; tri weights x2,
                       Gauss weights /2; product sum = ref_vol = 1
  LINE_6/QUAD_6  4-pt Gauss / 4x4 tensor (weights as-is, sum 2 / 4)

Orbits: simplices = distinct permutations of the full barycentric tuple
(lambda_0 = 1 - sum(coords) implicit); hexahedron = 48-element hyperoctahedral
group (permutations x flips x->1-x), cross-checked against %*N markers and the
file's commented pre-mapped lines.  Emitted numbers are .17g reprs of the
verified doubles (bit-identical round-trip through the C++ compiler).
"""
import math
import re
from itertools import permutations, product

IM = "/tmp/kilo/"
OUT = "/tmp/kilo/cpp_order6_blocks.txt"

# 4-point Gauss on [-1,1] (exact through degree 7); 20-digit tokens parse to
# the canonical doubles used for verification and emission
G4_XT = ["0.86113631159405257522", "0.33998104358485626480"]
G4_WT = ["0.34785484513745385737", "0.65214515486254614263"]


def parse_im(path):
    name = N = nbpt = None
    data = []
    for raw in open(path):
        s = raw.strip()
        if not s:
            continue
        count, prose = 1, None
        if "%" in s:
            head, comment = s.split("%", 1)
            s = head.strip()
            c = comment.strip()
            if c.startswith("*"):
                count = int(c[1:])
            else:
                m = re.search(r"full symmetric (\d+) points", c)
                if m:
                    prose = int(m.group(1))
        if not s:
            continue
        if re.match(r"^[A-Z]+ *=", s):
            k, v = [t.strip() for t in s.split("=", 1)]
            if k == "NAME":
                name = v
            elif k == "N":
                N = int(v)
            elif k == "NBPT":
                nbpt = int(v)
            continue
        if s.upper().startswith(("IM_", "GT_")):
            continue
        toks = [t.strip() for t in s.split(",")]
        coords = [float(t) for t in toks[1:-1]]
        assert len(coords) == N, (s, len(coords), N)
        data.append((int(toks[0]), coords, float(toks[-1]), count, prose))
    order = int(re.search(r"\((\d+)\)", name).group(1))
    assert len(data) == nbpt, (len(data), nbpt)
    return name, order, data


def parse_hex_mapped_comments(path):
    out = []
    for raw in open(path):
        s = raw.strip()
        if re.match(r"^%\d *,", s):
            toks = [t.strip() for t in s[1:].split(",")]
            out.append(([float(t) for t in toks[1:-1]], float(toks[-1])))
    return out


def simplex_orbits(data, expected_total, prose_sizes=None):
    pts, wts = [], []
    for i, (otype, coords, weight, count, prose) in enumerate(data):
        if prose_sizes is not None:
            assert prose == prose_sizes[i], (i, prose, prose_sizes[i])
        lam = (1.0 - math.fsum(coords),) + tuple(coords)
        seen = {}
        for perm in permutations(lam):
            cart = perm[1:]
            seen.setdefault(tuple(round(x, 15) for x in cart), cart)
        for key in sorted(seen):
            pts.append(seen[key])
            wts.append(weight)
    assert len(pts) == expected_total, (len(pts), expected_total)
    return pts, wts


def hex_orbits(data, expected_total):
    pts, wts = [], []
    for otype, coords, weight, count, prose in data:
        orbit = {}
        for perm in permutations(range(3)):
            for flips in product((0, 1), repeat=3):
                p = tuple((1.0 - coords[perm[k]]) if flips[k] else coords[perm[k]]
                          for k in range(3))
                orbit.setdefault(tuple(round(x, 15) for x in p), p)
        assert len(orbit) == count, (len(orbit), count, coords)
        for key in sorted(orbit):
            pts.append(orbit[key])
            wts.append(weight)
    assert len(pts) == expected_total, (len(pts), expected_total)
    return pts, wts


def deg_table(tag, pts, wts, exact_func, dim, claimed, measure):
    wsum = math.fsum(wts)
    print(f"== {tag}: {len(pts)} pts, claimed degree {claimed}")
    print(f"   weight sum = {wsum:.15e} (measure {measure:.15e}, "
          f"diff {wsum - measure:+.3e})")
    assert abs(wsum - measure) < 1e-14, wsum
    ok = True
    for d in range(claimed + 3):
        m, arg = 0.0, None
        for exps in product(range(d + 1), repeat=dim):
            if sum(exps) != d:
                continue
            q = math.fsum(w * math.prod(c ** e for c, e in zip(p, exps))
                          for p, w in zip(pts, wts))
            err = abs(q - exact_func(exps))
            if err > m:
                m, arg = err, exps
        if d <= claimed:
            ok &= m <= 1e-12
            status = "PASS" if m <= 1e-12 else "FAIL"
        else:
            status = "breaks" if m > 1e-9 else "exact-beyond-claim"
        print(f"   degree {d}: max|err| = {m:.3e} [{status}] worst={arg}")
    print(f"   verdict: {'USABLE' if ok else 'NOT USABLE'}\n")
    return ok


def simplex_exact(dim):
    def f(exps):
        d = sum(exps)
        num = 1
        for e in exps:
            num *= math.factorial(e)
        return num / math.factorial(d + dim)
    return f


def cube1d(e):
    return 2.0 / (e + 1) if e % 2 == 0 else 0.0


def emit_array(typ, name, n, vals, per_line=3):
    toks = [f"{v:.17g}" for v in vals]
    head = f"        {typ} {name}[{n}] = {{ "
    pad = " " * len(head)
    lines = []
    for i in range(0, n, per_line):
        chunk = ", ".join(toks[i:i + per_line])
        suffix = " };" if i + per_line >= n else ","
        lines.append((head if i == 0 else pad) + chunk + suffix)
    return "\n".join(lines)


def main():
    import sys as _sys

    log_lines = []

    class _Tee:
        def write(self, s):
            _sys.__stdout__.write(s)
            log_lines.append(s)

        def flush(self):
            _sys.__stdout__.flush()

    _sys.stdout = _Tee()
    blocks = []
    gx = [float(t) for t in G4_XT]
    gw = [float(t) for t in G4_WT]
    nodes = [-gx[0], -gx[1], gx[1], gx[0]]
    wnodes = [gw[0], gw[1], gw[1], gw[0]]

    # ---------------------------------------------------------------- LINE 6
    assert deg_table("LINE order 6 (4-pt Gauss on [-1,1], measure 2)",
                     [(x,) for x in nodes], wnodes, lambda e: cube1d(e[0]), 1, 6, 2.0)
    blocks.append(
        "=== __init_line: order 6 (4-pt Gauss) ===\n"
        "Manual context edits: throw guard at the top of __init_line `max_order > 5` ->\n"
        "`max_order > 6`; cap the orders 4,5 loop `order <= max_order` ->\n"
        "`order <= max_order && order <= 5`; add `if ( max_order == 5 ) return;` before\n"
        "the block below (the function ends right after it):\n\n"
        "        //order 6 - 4-point Gauss rule (exact through septic)\n"
        "        const T x_gauss_4a = T( 0.86113631159405257522 );\n"
        "        const T x_gauss_4b = T( 0.33998104358485626480 );\n"
        "        const T w_gauss_4a = T( 0.34785484513745385737 );\n"
        "        const T w_gauss_4b = T( 0.65214515486254614263 );\n"
        "        pnts_n[6] = 4;\n"
        "        weights[6][0] = w_gauss_4a;\n"
        "        weights[6][1] = w_gauss_4b;\n"
        "        weights[6][2] = w_gauss_4b;\n"
        "        weights[6][3] = w_gauss_4a;\n"
        "        pnts[6][0][0] = -x_gauss_4a;\n"
        "        pnts[6][1][0] = -x_gauss_4b;\n"
        "        pnts[6][2][0] = x_gauss_4b;\n"
        "        pnts[6][3][0] = x_gauss_4a;\n"
    )

    # ---------------------------------------------------------------- QUAD 6
    qX = [nodes[p // 4] for p in range(16)]
    qY = [nodes[p % 4] for p in range(16)]
    qW = [(wnodes[p // 4] / 2.0) * (wnodes[p % 4] / 2.0) for p in range(16)]
    assert deg_table("QUAD order 6 (4x4 tensor of 4-pt Gauss, measure 4)",
                     list(zip(qX, qY)), [4.0 * w for w in qW],
                     lambda e: cube1d(e[0]) * cube1d(e[1]), 2, 6, 4.0)
    blocks.append(
        "=== __init_quad: order 6 (4x4 tensor of 4-pt Gauss) ===\n"
        "Manual context: insert between `if ( max_order == 5 ) return;` and the throw;\n"
        "end the block with `if ( max_order == 6 ) return;` before the throw. Points are\n"
        "ordered x-slow / y-fast as in the X_2/Y_2 block; W_3 sums to one and is\n"
        "multiplied by ref_area in the fill loop:\n\n"
        "        //order 6 - direct product of 2 4th order Gauss quadratures\n"
        "        //4-point Gauss nodes on [-1, 1]: +-0.86113631159405257522, +-0.33998104358485626480;\n"
        "        //weights 0.34785484513745385737 (outer nodes), 0.65214515486254614263 (inner nodes);\n"
        "        //halved per direction so that W_3 sums to one\n"
        + emit_array("double", "W_3", 16, qW) + "\n"
        + emit_array("double", "X_3", 16, qX) + "\n"
        + emit_array("double", "Y_3", 16, qY) + "\n"
        + emit_array("double", "Z_3", 16, [0.0] * 16) + "\n"
        "\n"
        "        pnts_n[6] = 16;\n"
        "        for ( int pnt_i = 0; pnt_i < 16; pnt_i++ )\n"
        "        {\n"
        "            weights[6][pnt_i] = W_3[pnt_i] * ref_area;\n"
        "            pnts[6][pnt_i][0] = X_3[pnt_i];\n"
        "            pnts[6][pnt_i][1] = Y_3[pnt_i];\n"
        "            pnts[6][pnt_i][2] = Z_3[pnt_i];\n"
        "        };\n"
    )

    # ------------------------------------------------------------ TRIANGLE 6
    _, _, t_data = parse_im(IM + "TRIANGLE_6.IM")
    tri_pts, tri_wts = simplex_orbits(t_data, 12, prose_sizes=[3, 3, 6])
    assert deg_table("TRIANGLE order 6 (getfem IM_TRIANGLE(6), measure 0.5)",
                     tri_pts, tri_wts, simplex_exact(2), 2, 6, 0.5)
    blocks.append(
        "=== __init_triangle: order 6 (getfem IM_TRIANGLE(6), 12 pts) ===\n"
        "Manual context: insert between `if ( max_order == 5 ) return;` and the throw;\n"
        "end the block with `if ( max_order == 6 ) return;` before the throw. Weights are\n"
        "embedded as-is (sum = 0.5 = ref area), so no ref_area multiplication:\n\n"
        "        /// NOTE from getfem++ cubature/TRIANGLE_6.IM (Encyclopaedia of Cubature\n"
        "        /// Formulas), 12 points, exact through degree 6. Weights already account for\n"
        "        /// the reference triangle area (sum up to 0.5), so they are used as-is here\n"
        "        /// without multiplying on ref_area (as in the getfem blocks of __init_tetrahedron)\n"
        + emit_array("T", "W_5", 12, tri_wts) + "\n"
        + emit_array("T", "X_5", 12, [p[0] for p in tri_pts]) + "\n"
        + emit_array("T", "Y_5", 12, [p[1] for p in tri_pts]) + "\n"
        "        pnts_n[6] = 12;\n"
        "        for ( int pnt_i = 0; pnt_i < 12; pnt_i++ )\n"
        "        {\n"
        "            weights[6][pnt_i] = W_5[pnt_i];\n"
        "            pnts[6][pnt_i][0] = X_5[pnt_i];\n"
        "            pnts[6][pnt_i][1] = Y_5[pnt_i];\n"
        "            pnts[6][pnt_i][2] = T( 0.f );\n"
        "        };\n"
    )

    # -------------------------------------------------------------- TETRA 6
    _, _, g_data = parse_im(IM + "TETRA_6.IM")
    tet_pts, tet_wts = simplex_orbits(g_data, 24)
    for p in tet_pts:
        assert min(p) >= -1e-15 and math.fsum(p) <= 1.0 + 1e-15, p
    print("   tetra interiority: min coord %.15g, max coord-sum %.15g"
          % (min(min(p) for p in tet_pts), max(math.fsum(p) for p in tet_pts)))
    assert deg_table("TETRA order 6 (getfem IM_TETRAHEDRON(6), measure 1/6)",
                     tet_pts, tet_wts, simplex_exact(3), 3, 6, 1.0 / 6.0)
    blocks.append(
        "=== __init_tetrahedron: order 6 (getfem IM_TETRAHEDRON(6), 24 pts) ===\n"
        "Manual context: replaces the commented 15-point order-6 block; keep the commented\n"
        "order-8 TODO block and the throw after it; end the block with\n"
        "`if ( max_order == 6 ) return;` before the throw. Weights embedded as-is\n"
        "(sum = 1/6 = ref volume), no ref_vol multiplication:\n\n"
        "        /// NOTE from getfem++ cubature/TETRA_6.IM (Encyclopaedia of Cubature\n"
        "        /// Formulas), 24 points, exact through degree 6. Weights already account for\n"
        "        /// the reference tetrahedron volume (sum up to 1/6), so they are used as-is\n"
        "        /// here without multiplying on ref_vol (as in the getfem blocks above)\n"
        + emit_array("T", "W_5", 24, tet_wts) + "\n"
        + emit_array("T", "X_5", 24, [p[0] for p in tet_pts]) + "\n"
        + emit_array("T", "Y_5", 24, [p[1] for p in tet_pts]) + "\n"
        + emit_array("T", "Z_5", 24, [p[2] for p in tet_pts]) + "\n"
        "        pnts_n[6] = 24;\n"
        "        for ( int pnt_i = 0; pnt_i < 24; pnt_i++ )\n"
        "        {\n"
        "            weights[6][pnt_i] = W_5[pnt_i];\n"
        "            pnts[6][pnt_i][0] = X_5[pnt_i];\n"
        "            pnts[6][pnt_i][1] = Y_5[pnt_i];\n"
        "            pnts[6][pnt_i][2] = Z_5[pnt_i];\n"
        "        };\n"
    )
    # ---------------------------------------------------------- HEXAHEDRON 9
    _, _, hx_data = parse_im(IM + "HEXAHEDRON_9.IM")
    h_pts01, h_wts = hex_orbits(hx_data, 58)
    h_pts = [(2.0 * x - 1.0, 2.0 * y - 1.0, 2.0 * z - 1.0) for x, y, z in h_pts01]
    comments = parse_hex_mapped_comments(IM + "HEXAHEDRON_9.IM")
    assert len(comments) == len(hx_data) == 5
    mapped_set = {tuple(round(c, 12) for c in p) for p in h_pts}
    for (cpts, cw), (otype, coords, w, count, prose) in zip(comments, hx_data):
        mseed = tuple(2.0 * c - 1.0 for c in coords)
        assert tuple(round(c, 12) for c in mseed) in mapped_set, mseed
        assert abs(cw - 8.0 * w) < 1e-15, (cw, w)
    print("   hexa mapped-seed cross-check vs commented rows: OK")
    assert deg_table("HEXAHEDRON order-6 slot (getfem IM_HEXAHEDRON(9), measure 8)",
                     h_pts, [8.0 * w for w in h_wts],
                     lambda e: cube1d(e[0]) * cube1d(e[1]) * cube1d(e[2]), 3, 9, 8.0)
    blocks.append(
        "=== __init_hexahedron: order 6 slot (getfem IM_HEXAHEDRON(9), 58 pts) ===\n"
        "Manual context: insert after `if ( max_order == 5 ) return;` (before the commented\n"
        "27-point block / throw); end the block with `if ( max_order == 6 ) return;`. The .IM\n"
        "data lives on the 0..1 cube; points are mapped with x -> 2x - 1 and weights kept\n"
        "as-is (sum to one, multiplied by ref_vol in the fill loop as in the HEXAHEDRON(5)\n"
        "block):\n\n"
        "        //order 6 - HEXAHEDRON(9) from getfem++ see cubature/HEXAHEDRON_9.IM (originally was on\n"
        "        //0..1 cube and had 58 points with full hyperoctahedral symmetry; mapped to -1..1\n"
        "        //with x -> 2x - 1, weights sum to one and are multiplied on ref_vol below)\n"
        + emit_array("T", "W_3", 58, h_wts) + "\n"
        + emit_array("T", "X_3", 58, [p[0] for p in h_pts]) + "\n"
        + emit_array("T", "Y_3", 58, [p[1] for p in h_pts]) + "\n"
        + emit_array("T", "Z_3", 58, [p[2] for p in h_pts]) + "\n"
        "\n"
        "        pnts_n[6] = 58;\n"
        "        for ( int pnt_i = 0; pnt_i < 58; pnt_i++ )\n"
        "        {\n"
        "            weights[6][pnt_i] = W_3[pnt_i] * ref_vol;\n"
        "            pnts[6][pnt_i][0] = X_3[pnt_i];\n"
        "            pnts[6][pnt_i][1] = Y_3[pnt_i];\n"
        "            pnts[6][pnt_i][2] = Z_3[pnt_i];\n"
        "        };\n"
    )

    # --------------------------------------------------------------- PRISM 6
    pr_wt = [2.0 * w for w in tri_wts]
    pr_wg = [w / 2.0 for w in wnodes]
    pr_pts, pr_wts = [], []
    for iz in range(4):
        for it in range(12):
            pr_pts.append((tri_pts[it][0], tri_pts[it][1], nodes[iz]))
            pr_wts.append(pr_wt[it] * pr_wg[iz])
    assert deg_table("PRISM order 6 (IM_TRIANGLE(6) x 4-pt Gauss, measure 1)",
                     pr_pts, pr_wts,
                     lambda e: simplex_exact(2)(e[:2]) * cube1d(e[2]), 3, 6, 1.0)
    blocks.append(
        "=== __init_prism: order 6 (IM_TRIANGLE(6) x 4-pt Gauss, 48 pts) ===\n"
        "Manual context: insert after `if ( max_order == 5 ) return;` and before the throw;\n"
        "end the block with `if ( max_order == 6 ) return;`. Triangle weights are the getfem\n"
        "ones multiplied by 2 (sum to one, as in the 18/21-point blocks above), Gauss weights\n"
        "divided by 2 (sum to one); the product sums to one = ref_vol; z is the outer loop:\n\n"
        "        //order 6 - direct product of IM_TRIANGLE(6) (12 points) and 4-point Gauss\n"
        "        //rule on [-1, 1] (48 points); triangle weights are the getfem ones multiplied\n"
        "        //by 2 (sum to one as in the blocks above), Gauss weights divided by 2 (sum to\n"
        "        //one), so the product sums to one = ref_vol\n"
        + emit_array("T", "WT_5", 12, pr_wt) + "\n"
        + emit_array("T", "XT_5", 12, [p[0] for p in tri_pts]) + "\n"
        + emit_array("T", "YT_5", 12, [p[1] for p in tri_pts]) + "\n"
        + emit_array("T", "WG_5", 4, pr_wg, per_line=4) + "\n"
        + emit_array("T", "ZG_5", 4, nodes, per_line=4) + "\n"
        "        pnts_n[6] = 48;\n"
        "        for ( int iz = 0; iz < 4; ++iz )\n"
        "            for ( int it = 0; it < 12; ++it )\n"
        "            {\n"
        "                const int pnt_i = iz * 12 + it;\n"
        "                weights[6][pnt_i] = WT_5[it] * WG_5[iz] * ref_vol;\n"
        "                pnts[6][pnt_i][0] = XT_5[it];\n"
        "                pnts[6][pnt_i][1] = YT_5[it];\n"
        "                pnts[6][pnt_i][2] = ZG_5[iz];\n"
        "            };\n"
    )

    # ------------------------------------------------- TETRA_5 c/d swap fix
    sq15 = math.sqrt(15.0)
    A = (7.0 + sq15) / 34.0
    B = (7.0 - sq15) / 34.0
    C = (13.0 + 3.0 * sq15) / 34.0
    D = (13.0 - 3.0 * sq15) / 34.0
    E = (5.0 - sq15) / 20.0
    F = (5.0 + sq15) / 20.0
    H = (2665.0 - 14.0 * sq15) / 226800.0
    Iw = (2665.0 + 14.0 * sq15) / 226800.0
    X5c = [0.25, A, D, A, A, B, C, B, B, E, E, F, E, F, F]
    Y5c = [0.25, A, A, D, A, B, B, C, B, E, F, E, F, E, F]
    Z5c = [0.25, A, A, A, D, B, B, B, C, F, E, E, F, F, E]
    W5c = [8.0 / 405.0, H, H, H, H, Iw, Iw, Iw, Iw,
           5.0 / 567.0, 5.0 / 567.0, 5.0 / 567.0, 5.0 / 567.0, 5.0 / 567.0, 5.0 / 567.0]
    _, _, t5_data = parse_im(IM + "TETRA_5.IM")
    t5_pts, t5_wts = simplex_orbits(t5_data, 15, prose_sizes=[None, 4, 4, 6])
    corr = sorted(zip(X5c, Y5c, Z5c, W5c))
    imr = sorted(tuple(p) + (w,) for p, w in zip(t5_pts, t5_wts))
    for c4, i4 in zip(corr, imr):
        assert max(abs(c4[k] - i4[k]) for k in range(3)) < 1e-14, (c4, i4)
        assert abs(c4[3] - i4[3]) < 1e-14, (c4, i4)
    print("   TETRA_5 corrected symbolic arrays == .IM orbit expansion: OK")
    assert deg_table("TETRA order 5 (corrected c/d orbit assembly, measure 1/6)",
                     [c[:3] for c in corr], [c[3] for c in corr],
                     simplex_exact(3), 3, 5, 1.0 / 6.0)
    blocks.append(
        "=== __init_tetrahedron: order-5 c/d swap fix (existing block, symbolic) ===\n"
        "Replace the X_4/Y_4/Z_4 initializer lines of the existing order-5 block (W_4 is\n"
        "unchanged). Appendix B's point table swaps c/d for the two 4-point orbits relative\n"
        "to cubature/TETRA_5.IM: the weight-h orbit must use d = 1 - 3a and the weight-i\n"
        "orbit must use c = 1 - 3b. Verified exact through degree 5 with this assembly:\n\n"
        "        //NOTE appendix B point table swaps c/d for the two 4-point orbits relative to\n"
        "        //cubature/TETRA_5.IM (weight-h orbit uses d = 1 - 3a, weight-i orbit uses\n"
        "        //c = 1 - 3b); rule is exact through degree 5 with the corrected assembly\n"
        "        T X_4[15] = { 1. / 4., a, d, a, a, b, c, b, b, e, e, f, e, f, f };\n"
        "        T Y_4[15] = { 1. / 4., a, a, d, a, b, b, c, b, e, f, e, f, e, f };\n"
        "        T Z_4[15] = { 1. / 4., a, a, a, d, b, b, b, c, f, e, e, f, f, e };\n"
        "\n"
        "Numeric record of the corrected arrays (.17g):\n"
        + emit_array("//", "X_4", 15, X5c) + "\n"
        + emit_array("//", "Y_4", 15, Y5c) + "\n"
        + emit_array("//", "Z_4", 15, Z5c) + "\n"
        + emit_array("//", "W_4", 15, W5c) + "\n"
    )

    _sys.stdout = _sys.__stdout__
    with open(OUT, "w") as f:
        f.write("Order-6 cubature blocks for contrib/NMFD/include/nmfd/mesh/cubature_reference.h\n")
        f.write("Sources: getfem++ cubature/{TRIANGLE_6,TETRA_6,HEXAHEDRON_9}.IM + analytic 4-pt Gauss.\n")
        f.write("All rules verified exact through their claimed degree (monomial test, see report).\n")
        f.write("Line refs are to the pre-edit file; blocks contain only the novel part - add the\n"
        "`if ( max_order == 5/6 ) return;` guards and throws manually as noted.\n\n")
        f.write("PLUMBED EDITS (manual, outside this file's blocks):\n")
        f.write("  * cubature_reference.h: face_cubature_reference_max_pnts_n<6> = 16 + `case 6` in\n")
        f.write("    get_face_cubature_reference_max_pnts_n\n")
        f.write("  * device_dg_qubature_ref_impl.h: `* 2 + 1` -> `* 2 + 2` at the DEFINE_CONSTANT_BUFFER\n")
        f.write("    cub_ref macro, copy_data_to_const_buf specialization + getter, generic decl, and\n")
        f.write("    qub_reference_t in init(); init() guards vol/faces_qub_order -> capacity checks\n")
        f.write("    `> NMFD_DG_MAX_POLY_ORDER * 2 + 2`; buffer sizing -> get_cubature_reference_max_pnts_n(\n")
        f.write("    vol_qub_order) / get_face_cubature_reference_max_pnts_n( faces_qub_order)\n")
        f.write("  * device_dg_qubature_ref_funcs.h: qub_reference_t `* 2 + 1` -> `* 2 + 2`\n")
        f.write("  * dg/detail/const_data_access.h: get_cub_ref() `* 2 + 1` -> `* 2 + 2`\n")
        f.write("  * device_dg_qubature_ref.h: init() doc comment (orders up to NMFD_DG_MAX_POLY_ORDER*2+2)\n\n")
        for b in blocks:
            f.write(b)
            f.write("\n")
        f.write("=" * 78 + "\nVERIFICATION REPORT\n" + "=" * 78 + "\n")
        f.write("".join(log_lines))
    print("\nwrote %s" % OUT)


if __name__ == "__main__":
    main()