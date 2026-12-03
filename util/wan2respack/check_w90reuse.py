#!/usr/bin/env python3
"""
check_w90reuse.py -- independent checks of a finished dir-wan/ (written by
w90reuse.py or by gen_wan.x) against the Wannier90 checkpoint.

Run it in the directory that contains dir-wan/, dir-wfn/, dat.sample_mk and
dat.kg_respack. Only dir-wan/dat.wan, the small text files and seedname.chk
are read (not dat.wfn, not the QE save).

Checks
  1. dat.ns-nb and dat.umat equal what the checkpoint implies            (hard)
  2. Wannier coefficients in dat.wan are orthonormal at every k          (hard)
  3. with --nnkp: the overlaps M_mn(k,b) = <u_mk|u_n,k+b> recomputed from
     dat.wan equal the M matrix stored by Wannier90 in the checkpoint,
     element by element.                                                 (hard)
     This fails if the band window, the k-point map, the G-vector
     relabelling or the U matrices are wrong, or if the NSCF wavefunctions
     are not the ones Wannier90 was run on.
  4. Wannier centres recomputed from dat.wan (finite differences along the
     reciprocal lattice vectors) versus the centres stored by Wannier90.
     Approximate (different finite-difference formula), informative only.

seedname.nnkp is the file written by `wannier90.x -pp seedname`; it can be
regenerated at any time, it only depends on seedname.win.

Exit status 0 if all hard checks pass, 1 otherwise.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w90reuse as wr  # noqa: E402

TOL_M = 1e-6      # mmn files carry 12 decimals
TOL_U = 1e-10
TOL_S = 1e-8


def read_nnkp(fname, nk):
    with open(fname) as f:
        lines = [ln.strip() for ln in f]
    try:
        i0 = [ln.lower() for ln in lines].index("begin nnkpts")
    except ValueError:
        sys.exit("ERROR: 'begin nnkpts' not found in %s" % fname)
    nntot = int(lines[i0 + 1])
    dat = np.array([ln.split() for ln in lines[i0 + 2:i0 + 2 + nk * nntot]], dtype=int)
    if dat.shape != (nk * nntot, 5) or not np.array_equal(dat[:, 0], np.repeat(np.arange(1, nk + 1), nntot)):
        sys.exit("ERROR: unexpected nnkpts block in %s" % fname)
    return nntot, (dat[:, 1] - 1).reshape(nk, nntot), dat[:, 2:5].reshape(nk, nntot, 3)


def read_umat(fname, ndimwin_resp, nw):
    with open(fname) as f:
        f.readline()
        txt = f.read()
    v = np.array(txt.replace("(", " ").replace(")", " ").replace(",", " ").split(), dtype=float)
    z = v[0::2] + 1j * v[1::2]
    if len(z) != int(np.sum(ndimwin_resp)) * nw:
        sys.exit("ERROR: dat.umat has %d entries, expected %d" % (len(z), int(np.sum(ndimwin_resp)) * nw))
    out, p = [], 0
    for nd in ndimwin_resp:
        out.append(z[p:p + nd * nw].reshape(nd, nw))
        p += nd * nw
    return out


class WanData:
    """dat.wan + dat.kg_respack in memory."""

    def __init__(self, nk):
        fr = wr.FortranReader("dir-wan/dat.wan")
        self.nw = int(fr.ints()[0])
        self.G, self.C, self.order, self.skey = [], [], [], []
        for j, g in enumerate(wr.iter_kg_respack(nk)):
            c = fr.cplx().reshape(self.nw, -1)
            if c.shape[1] != len(g):
                sys.exit("ERROR: k %d: %d coefficients in dat.wan, %d G-vectors in dat.kg_respack"
                         % (j + 1, c.shape[1], len(g)))
            key = wr._keys(g)
            o = np.argsort(key)
            self.G.append(g)
            self.C.append(c)
            self.order.append(o)
            self.skey.append(key[o])
        fr.close()

    def overlap(self, j, j2, shift):
        """M[m,n] = sum_G conj(C_j[m,G]) C_j2[n,G+shift]"""
        ka = wr._keys(self.G[j] + np.asarray(shift, dtype=np.int64))
        sk = self.skey[j2]
        pos = np.clip(np.searchsorted(sk, ka), 0, len(sk) - 1)
        ok = sk[pos] == ka
        idx = self.order[j2][pos[ok]]
        return self.C[j][:, ok].conj() @ self.C[j2][:, idx].T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chk", required=True, help="Wannier90 seedname.chk")
    p.add_argument("--nnkp", help="seedname.nnkp (enables the exact overlap check)")
    a = p.parse_args()

    ok_all = True

    def verdict(name, value, tol):
        nonlocal ok_all
        good = value < tol
        ok_all = ok_all and good
        print("  %-58s %.3e  (tol %.0e)  %s" % (name, value, tol, "PASS" if good else "FAIL"))

    c = wr.read_chk(a.chk)
    nk, nw = c["num_kpts"], c["num_wann"]
    nex_lower, low, ndimwin = wr.chk_band_offsets(c)
    print("checkpoint: %s" % c["header"])
    print("  num_wann=%d num_bands=%d num_kpts=%d mp_grid=%s disentangled=%s nntot=%d"
          % (nw, c["num_bands"], nk, tuple(int(x) for x in c["mp_grid"]), c["have_disentangled"], c["nntot"]))
    print("  excluded bands: %d (below window: %d)" % (c["num_exclude_bands"], nex_lower))
    print("  QE bands used per k-point: first %d..%d, last %d..%d"
          % (low.min() + 1, low.max() + 1, (low + ndimwin).min(), (low + ndimwin).max()))

    k_resp = wr.read_sample_mk()
    if len(k_resp) != nk:
        sys.exit("ERROR: dat.sample_mk has %d k-points, checkpoint %d" % (len(k_resp), nk))
    imap, G0 = wr.kpoint_map(k_resp, c["kpt_latt"])        # RESPACK j -> W90 imap[j]; k_w90 = k_resp + G0
    inv = np.empty(nk, dtype=int)
    inv[imap] = np.arange(nk)
    print("k-points: %d reordered, %d shifted by a reciprocal lattice vector"
          % (int(np.sum(imap != np.arange(nk))), int(np.sum(np.abs(G0).sum(axis=1) > 0))))

    print("check 1: small files in dir-wan")
    nsnb = np.loadtxt("dir-wan/dat.ns-nb", dtype=int).reshape(-1, 2)
    uniq = sorted(set(map(tuple, nsnb.tolist())))
    print("  dat.ns-nb distinct (Ns, Nb): %s%s" % (uniq[:6], " ..." if len(uniq) > 6 else ""))
    bad = int(np.sum((nsnb[:, 0] != low[imap]) | (nsnb[:, 1] != ndimwin[imap]))) if len(nsnb) == nk else nk
    verdict("dat.ns-nb rows differing from the checkpoint", float(bad), 0.5)
    if bad == 0:
        um = read_umat("dir-wan/dat.umat", nsnb[:, 1], nw)
        verdict("max |dat.umat - Uopt.U of checkpoint|",
                max(np.abs(um[j] - wr.unt_matrix(c, imap[j])).max() for j in range(nk)), TOL_U)

    print("check 2: orthonormality of dat.wan")
    w = WanData(nk)
    if w.nw != nw:
        sys.exit("ERROR: dat.wan has %d Wannier functions, checkpoint %d" % (w.nw, nw))
    verdict("max |<w_m(k)|w_n(k)> - delta_mn|",
            max(np.abs(w.C[j].conj() @ w.C[j].T - np.eye(nw)).max() for j in range(nk)), TOL_S)

    if a.nnkp:
        print("check 3: overlaps M(k,b) from dat.wan vs M matrix in the checkpoint")
        nntot, nnlist, nncell = read_nnkp(a.nnkp, nk)
        if nntot != c["nntot"]:
            sys.exit("ERROR: nntot=%d in nnkp, %d in checkpoint" % (nntot, c["nntot"]))
        d1 = d2 = 0.0
        worst = (0.0, 0, 0)
        for i in range(nk):
            j = inv[i]
            for nn in range(nntot):
                i2 = nnlist[i, nn]
                j2 = inv[i2]
                # u_{k+b} = exp(-i Gb r) u_{k2};  W90 label G = RESPACK label G' - G0
                M = w.overlap(j, j2, nncell[i, nn] + G0[j2] - G0[j])
                Mc = c["m_matrix"][:, :, nn, i]
                e = np.abs(M - Mc).max()
                if e > worst[0]:
                    worst = (e, i + 1, nn + 1)
                d1 = max(d1, e)
                # in case the checkpoint M were not rotated by U (not expected)
                Mr = c["u_matrix"][:, :, i].conj().T @ Mc @ c["u_matrix"][:, :, i2]
                d2 = max(d2, np.abs(M - Mr).max())
        if d1 >= TOL_M and d2 < TOL_M:
            print("  NOTE: checkpoint M is stored without the U rotation; compared after rotating it")
            verdict("max |M(dat.wan) - U^+ M(chk) U|", d2, TOL_M)
        else:
            verdict("max |M(dat.wan) - M(chk)| over %d overlaps" % (nk * nntot), d1, TOL_M)
            if d1 >= TOL_M:
                print("  worst element at Wannier90 k-point %d, neighbour %d" % (worst[1], worst[2]))
    else:
        print("check 3: skipped (no --nnkp); this is the decisive check, please provide seedname.nnkp")

    print("check 4: Wannier centres from dat.wan vs Wannier90 (approximate, informative)")
    A = np.loadtxt("dir-wfn/dat.lattice")                   # rows a_i, bohr
    s = np.zeros((nw, 3))
    for d in range(3):
        N = int(c["mp_grid"][d])
        acc = np.zeros(nw)
        e = np.zeros(3)
        e[d] = 1.0 / N
        for j in range(nk):
            diff = k_resp[j] + e - k_resp
            hit = np.where(np.abs(diff - np.round(diff)).max(axis=1) < 1e-5)[0]
            if len(hit) != 1:
                sys.exit("ERROR: neighbour of RESPACK k-point %d along b%d not found" % (j + 1, d + 1))
            j2 = hit[0]
            M = w.overlap(j, j2, np.round(diff[j2]).astype(np.int64))
            acc += np.angle(np.diag(M))
        s[:, d] = -N / (2 * np.pi) * acc / nk
    cen = s @ A
    ref = np.loadtxt("dir-wan/dat.wan-center", comments="#").reshape(-1, 3)
    dfrac = (cen - ref) @ np.linalg.inv(A)
    dfrac -= np.round(dfrac)                                # centres are defined modulo lattice vectors
    dcart = dfrac @ A
    print("    n      from dat.wan (bohr, mod lattice)        Wannier90 (bohr)             |diff| (bohr)")
    for n in range(nw):
        print("  %3d  %10.5f %10.5f %10.5f   %10.5f %10.5f %10.5f   %9.5f"
              % ((n + 1,) + tuple(ref[n] + dcart[n]) + tuple(ref[n]) + (np.linalg.norm(dcart[n]),)))
    worstc = np.abs(dfrac).max()
    print("  largest deviation in units of a lattice vector: %.4f  -> %s"
          % (worstc, "consistent" if worstc < 0.02 else
             "LARGE (expected only for coarse k-grids / strongly non-orthogonal cells; see check 3)"))

    print("RESULT: %s" % ("all hard checks PASSED" if ok_all else "at least one hard check FAILED"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
