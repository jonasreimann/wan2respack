#!/usr/bin/env python3
"""
w90reuse.py -- build RESPACK inputs (dir-wfn, dir-wan) from an EXISTING
Quantum ESPRESSO full-grid NSCF (HDF5 wavefunctions) and an EXISTING
Wannier90 checkpoint, without any new DFT run.

Use case: the NSCF was run with nosym=.true. on an explicit full k-point list
(e.g. from kmesh.pl) and Wannier90 was run on it. RESPACK expects the
Wannier functions on its own k-point list (order and folding produced by
gen_mk.x), so the existing data are re-indexed:

  RESPACK point k_R  ==  your point k_i - G0   (G0 integer)
  psi(k_i) = sum_G c(G) e^{i(k_i+G)r} = sum_G c(G) e^{i(k_R+G+G0)r}
  =>  same Bloch state, G-label G' = G + G0, coefficients unchanged.

The U matrices in seedname.chk stay valid because the wavefunctions are not
recomputed, only relabelled.

Steps (all done by one invocation unless --skip-dir-wfn is given):
  1. dir-wfn/  from <prefix>.save (XML + wfcN.hdf5), bands 1..NB_keep only
  2. run gen_mk.x  -> dat.sample_mk, dat.kg_respack
  3. read seedname.chk (Wannier90 3.x, unformatted)
  4. map RESPACK k-points -> your k-points (+G0)
  5. dir-wan/dat.wan  streamed k-point by k-point (only window bands read)
  6. dir-wan/dat.umat, dat.ns-nb, dat.wan-center
  7. self checks (orthonormality of Wannier coefficients)

Output files have the same format as those of gen_wan.x.
Restrictions: no spin (npol=1, nspin=1), no gamma tricks.

Notes:
  * dir-wfn written here is the one RESPACK itself reads. calc_chiqw sums the
    polarization over the bands present in dir-wfn, so empty bands must be
    kept for cRPA (--keep-bands all, the default).
  * With nsym=1 RESPACK generates half of its k-points by time reversal,
    psi(-k) = conj(psi(k)), and does not read the NSCF psi(-k). dat.umat at
    those points refers to the NSCF psi(-k), i.e. it can differ from RESPACK's
    band gauge by a phase per band (a rotation inside degenerate subspaces).
    dat.wan is not affected. Irrelevant for isolated target bands without
    disentanglement, where sum_w |U(n,w)|^2 = 1.
  * gen_mk.x and RESPACK only enumerate G-vectors with Miller indices in
    -NGL..NGL (NGL1..3 = 150 in m_rd_dat_wfn.f90).
"""

import argparse
import os
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qe2respack as q2r  # noqa: E402  (XML readers shared with stock wan2respack)

BOHR = 0.529177  # same constant as generate_wan.f90
NGL = 150        # NGL1..3 of make_KG0 in m_rd_dat_wfn.f90 (same value in RESPACK)
LOG = None


def log(msg=""):
    print(msg)
    if LOG is not None:
        LOG.write(msg + "\n")
        LOG.flush()


def die(msg):
    log("ERROR: " + msg)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Fortran unformatted sequential I/O (4-byte record markers, native endian)
# ---------------------------------------------------------------------------
class FortranReader:
    def __init__(self, fname):
        self.f = open(fname, "rb")

    def record(self):
        head = self.f.read(4)
        if len(head) < 4:
            raise EOFError
        n = struct.unpack("<i", head)[0]
        if n < 0:
            raise RuntimeError("Fortran sub-records (>2GB) are not supported")
        data = self.f.read(n)
        tail = self.f.read(4)
        if len(data) != n or len(tail) != 4:
            raise RuntimeError("truncated Fortran record (file incomplete?)")
        if struct.unpack("<i", tail)[0] != n:
            raise RuntimeError("corrupt Fortran record markers")
        return data

    def ints(self):
        return np.frombuffer(self.record(), dtype="<i4")

    def reals(self):
        return np.frombuffer(self.record(), dtype="<f8")

    def cplx(self):
        return np.frombuffer(self.record(), dtype="<c16")

    def close(self):
        self.f.close()


def write_record(f, payload):
    n = len(payload)
    if n > 2**31 - 1:
        raise RuntimeError("record > 2GB")
    f.write(struct.pack("<i", n))
    f.write(payload)
    f.write(struct.pack("<i", n))


# ---------------------------------------------------------------------------
# Wannier90 checkpoint (3.x unformatted), same records as generate_wan.f90
# ---------------------------------------------------------------------------
def read_chk(fname):
    r = FortranReader(fname)
    c = {}
    c["header"] = r.record().decode(errors="replace").strip()
    c["num_bands"] = int(r.ints()[0])
    c["num_exclude_bands"] = int(r.ints()[0])
    c["exclude_bands"] = np.array(r.ints(), dtype=int)
    c["real_lattice"] = r.reals().reshape((3, 3), order="F")  # [i,j]: i-th vector, j-th comp
    c["recip_lattice"] = r.reals().reshape((3, 3), order="F")
    nk = int(r.ints()[0])
    c["num_kpts"] = nk
    c["mp_grid"] = r.ints().copy()
    c["kpt_latt"] = r.reals().reshape((3, nk), order="F").T.copy()  # (nk,3)
    c["nntot"] = int(r.ints()[0])
    nw = int(r.ints()[0])
    c["num_wann"] = nw
    c["checkpoint"] = r.record().decode(errors="replace").strip()
    c["have_disentangled"] = bool(r.ints()[0])
    nb = c["num_bands"]
    if c["have_disentangled"]:
        c["omega_invariant"] = float(r.reals()[0])
        c["lwindow"] = (r.ints().reshape((nb, nk), order="F") != 0)
        c["ndimwin"] = np.array(r.ints(), dtype=int)
        c["u_matrix_opt"] = r.cplx().reshape((nb, nw, nk), order="F")
    else:
        if nb != nw:
            raise RuntimeError("num_bands != num_wann without disentanglement")
        c["lwindow"] = np.ones((nb, nk), dtype=bool)
        c["ndimwin"] = np.full(nk, nb, dtype=int)
        c["u_matrix_opt"] = np.zeros((nb, nw, nk), dtype=complex)
        for ik in range(nk):
            c["u_matrix_opt"][:, :, ik] = np.eye(nb)
    c["u_matrix"] = r.cplx().reshape((nw, nw, nk), order="F")
    # overlaps <u_mk|u_n,k+b> in the Wannier gauge; only used by check_w90reuse.py
    c["m_matrix"] = r.cplx().reshape((nw, nw, c["nntot"], nk), order="F")
    c["wannier_centres"] = r.reals().reshape((3, nw), order="F")
    r.close()
    return c


def chk_band_offsets(c):
    """Replicates write_nsnb of generate_wan.f90 -> (ndim_exclude_low[nk], ndimwin[nk])."""
    ex = np.sort(c["exclude_bands"])
    nex_lower = 0
    for n, b in enumerate(ex, start=1):
        if b != n:
            break
        nex_lower = n
    nex_upper = len(ex) - nex_lower
    if nex_upper > 0:
        upper = ex[nex_lower:]
        expect = np.arange(c["num_bands"] + nex_lower + 1,
                           c["num_bands"] + nex_lower + 1 + nex_upper)
        if not np.array_equal(upper, expect):
            die("exclude_bands is not one block at the bottom plus one at the top; "
                "excluding intermediate bands is not supported (same as gen_wan.x)")
    nk = c["num_kpts"]
    low = np.zeros(nk, dtype=int)
    for ik in range(nk):
        first = np.argmax(c["lwindow"][:, ik])  # first True (0-based)
        if not c["lwindow"][first, ik]:
            die("empty disentanglement window at k-point %d" % (ik + 1))
        low[ik] = nex_lower + first
    return nex_lower, low, c["ndimwin"].copy()


def unt_matrix(c, ik):
    """UNT(ib,iw) = sum_jw U(jw,iw) Uopt(ib,jw), ib=1..ndimwin(ik)."""
    nd = c["ndimwin"][ik]
    return c["u_matrix_opt"][:nd, :, ik] @ c["u_matrix"][:, :, ik]


# ---------------------------------------------------------------------------
# QE HDF5 wavefunction files
# ---------------------------------------------------------------------------
def _attr(h, name):
    v = h.attrs[name]
    if isinstance(v, (bytes, np.bytes_)):
        v = v.decode()
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.reshape(-1)[0]
        if isinstance(v, (bytes, np.bytes_)):
            v = v.decode()
    return v


def _truthy(v):
    if isinstance(v, str):
        return "T" in v.upper()
    return bool(v)


class QEWfcH5:
    def __init__(self, save_dir, ik):
        import h5py
        self.fname = os.path.join(save_dir, "wfc%d.hdf5" % (ik + 1))
        if not os.path.exists(self.fname):
            die("%s not found (expected QE HDF5 wavefunctions)" % self.fname)
        self.h = h5py.File(self.fname, "r")
        h = self.h
        self.igwx = int(_attr(h, "igwx"))
        self.nbnd = int(_attr(h, "nbnd"))
        self.npol = int(_attr(h, "npol"))
        self.gamma_only = _truthy(_attr(h, "gamma_only"))
        self.scalef = float(_attr(h, "scale_factor")) if "scale_factor" in h.attrs else 1.0
        if self.npol != 1:
            die("%s: npol=%d, spinor wavefunctions are not supported" % (self.fname, self.npol))
        if self.gamma_only:
            die("%s: gamma_only wavefunctions are not supported" % self.fname)
        if "MillerIndices" not in h or "evc" not in h:
            die("%s: datasets MillerIndices/evc not found; found %s" % (self.fname, list(h.keys())))
        mi = h["MillerIndices"]
        if mi.shape != (self.igwx, 3):
            die("%s: MillerIndices shape %s, expected (%d,3)" % (self.fname, mi.shape, self.igwx))
        ev = h["evc"]
        if ev.shape != (self.nbnd, 2 * self.igwx):
            die("%s: evc shape %s, expected (%d,%d)" % (self.fname, ev.shape, self.nbnd, 2 * self.igwx))

    def miller(self):
        return np.array(self.h["MillerIndices"][...], dtype=np.int64)

    def bands(self, b0, b1):
        """complex coefficients of bands b0..b1-1 (0-based), shape (b1-b0, igwx)."""
        raw = np.ascontiguousarray(self.h["evc"][b0:b1, :], dtype="<f8")
        return raw.view("<c16")

    def close(self):
        self.h.close()


# ---------------------------------------------------------------------------
# Step 1: dir-wfn from the QE save (equivalent to qe2respack.py, HDF5 input)
# ---------------------------------------------------------------------------
def read_qe_xml(save_dir):
    xmlfile = os.path.join(save_dir, "data-file-schema.xml")
    if not os.path.exists(xmlfile):
        die("%s not found" % xmlfile)
    root = ET.parse(xmlfile).getroot()
    d = {}
    d["num_k"], d["num_b"], d["eFermi"] = q2r.band_structure_info(root)
    d["k_cart"] = q2r.kpoint_coords(root, d["num_k"])
    d["num_Gk"] = q2r.number_of_GK_vectors(root, d["num_k"])
    d["A"], d["celldm"] = q2r.latvectors(root)
    d["atom_positions"], d["atom_symbs"] = q2r.atoms_information(root)
    d["Ecut"] = q2r.wfc_cutoff(root)
    d["mat_sym"], d["ftau"] = q2r.symmetry(root)
    d["eig"] = q2r.eigenvalues(save_dir, d["num_k"], d["num_b"])
    d["k_crys"] = (np.dot(d["A"], d["k_cart"]) / d["celldm"]).T.copy()  # (nk,3)
    bs = root.find("output").find("band_structure")
    lsda = bs.find("lsda")
    nc = bs.find("noncolin")
    if (lsda is not None and lsda.text.strip().lower() == "true") or \
       (nc is not None and nc.text.strip().lower() == "true"):
        die("spin-polarized / noncollinear calculations are not supported")
    return d


def write_dir_wfn(save_dir, d, nb_keep, write_wfn, block):
    nk = d["num_k"]
    os.mkdir("dir-wfn")
    log("Step 1: writing dir-wfn/ (%d k-points, bands 1..%d of %d)" % (nk, nb_keep, d["num_b"]))

    with open("dir-wfn/dat.sample-k", "w") as f:
        f.write("{0}\n".format(nk))
        for k in d["k_crys"]:
            f.write("{0} {1} {2}\n".format(k[0], k[1], k[2]))
    A = d["A"]
    with open("dir-wfn/dat.lattice", "w") as f:
        for i in range(3):
            f.write("{0} {1} {2}\n".format(A[i, 0], A[i, 1], A[i, 2]))
    with open("dir-wfn/dat.bandcalc", "w") as f:
        f.write("{0}\n".format(d["Ecut"] * 2.0))
        f.write("{0}\n".format(d["eFermi"]))
        f.write("0.0\n")
    with open("dir-wfn/dat.nkm", "w") as f:
        for n in d["num_Gk"]:
            f.write("{0}\n".format(n))
    with open("dir-wfn/dat.eigenvalue", "w") as f:
        f.write("{0}\n".format(nb_keep))
        for k in range(nk):
            for i in range(nb_keep):
                f.write(str(d["eig"][k, i]))
                f.write("\n")
    Ainv = np.linalg.inv(A.transpose())
    with open("dir-wfn/dat.atom_position", "w") as f:
        f.write("{0}\n".format(len(d["atom_symbs"])))
        X = np.dot(Ainv, d["atom_positions"])
        for i, s in enumerate(d["atom_symbs"]):
            f.write("{0} {1} {2} {3}\n".format(s, X[0, i], X[1, i], X[2, i]))
    # symmetry: identical algorithm to qe2respack.py
    ftau, mat_sym = d["ftau"], d["mat_sym"]
    n_sym = ftau.shape[1]
    with open("dir-wfn/dat.symmetry", "w") as f:
        for i in range(1, 1001):
            tmp = (ftau * i) - (ftau * i).round()
            if (abs(tmp) <= 1.0e-7).all():
                f.write("{0}\n".format(n_sym))
                f.write("{0}\n".format(i))
                tau = -((ftau * i).round())
                break
        for i in range(n_sym):
            mat = np.linalg.inv(mat_sym[:, :, i].astype(float))
            f.write("".join("{0} ".format(int(mat[j, k])) for j in range(3) for k in range(3)))
            f.write("\n")
            f.write("{0} {1} {2}\n".format(int(tau[0, i]), int(tau[1, i]), int(tau[2, i])))

    fk = open("dir-wfn/dat.kg", "w")
    fw = open("dir-wfn/dat.wfn", "wb") if write_wfn else None
    if fw:
        write_record(fw, struct.pack("<i", 1))
    t0 = time.time()
    for ik in range(nk):
        w = QEWfcH5(save_dir, ik)
        if w.igwx != d["num_Gk"][ik]:
            die("k-point %d: igwx=%d in HDF5 but npw=%d in XML" % (ik + 1, w.igwx, d["num_Gk"][ik]))
        if w.nbnd != d["num_b"]:
            die("k-point %d: nbnd=%d in HDF5 but %d in XML" % (ik + 1, w.nbnd, d["num_b"]))
        if abs(w.scalef - 1.0) > 1e-12:
            log("  WARNING: k-point %d has scale_factor=%g (ignored, as in qe2respack)" % (ik + 1, w.scalef))
        mi = w.miller()
        # RESPACK k-points are shifted by |G0| <= 1 w.r.t. the input ones
        if np.abs(mi).max() + 1 > NGL:
            die("k-point %d: Miller index %d (+1 for refolding) exceeds the limit %d of "
                "gen_mk.x/RESPACK; raise NGL1..3 in m_rd_dat_wfn.f90 of wan2respack AND "
                "of RESPACK and recompile both" % (ik + 1, np.abs(mi).max(), NGL))
        fk.write("{0}\n".format(w.igwx))
        fk.write("".join("%d %d %d\n" % (g[0], g[1], g[2]) for g in mi))
        if fw:
            for b0 in range(0, nb_keep, block):
                b1 = min(b0 + block, nb_keep)
                C = w.bands(b0, b1)
                for ib in range(b1 - b0):
                    write_record(fw, C[ib].tobytes())
        w.close()
        log("  k %3d/%d  npw=%d  (%.1fs)" % (ik + 1, nk, mi.shape[0], time.time() - t0))
    fk.close()
    if fw:
        fw.close()
    else:
        log("  dat.wfn NOT written (--no-dat-wfn)")


def read_dir_wfn_meta():
    with open("dir-wfn/dat.sample-k") as f:
        nk = int(f.readline())
        k = np.array([[float(x) for x in f.readline().split()] for _ in range(nk)])
    A = np.loadtxt("dir-wfn/dat.lattice")
    nkm = np.loadtxt("dir-wfn/dat.nkm", dtype=int).reshape(-1)
    with open("dir-wfn/dat.symmetry") as f:
        nsym = int(f.readline())
    return k, A, nkm, nsym


# ---------------------------------------------------------------------------
# Step 2: gen_mk.x
# ---------------------------------------------------------------------------
def run_gen_mk(gen_mk):
    log("Step 2: running %s" % gen_mk)
    for fn in ["dat.sample_mk", "dat.kg_respack"]:
        if os.path.exists(fn):
            os.remove(fn)
    res = subprocess.run([gen_mk])
    # gen_mk.x exits with status 0 on its internal STOPs; the missing file is the real test
    if res.returncode != 0 or not os.path.exists("dat.kg_respack"):
        tail = ""
        if os.path.exists("LOG.mk"):
            with open("LOG.mk") as f:
                tail = "".join(f.readlines()[-5:])
        die("gen_mk.x failed; last lines of LOG.mk:\n" + tail)


def read_sample_mk():
    with open("dat.sample_mk") as f:
        nk = int(f.readline())
        return np.array([[float(x) for x in f.readline().split()] for _ in range(nk)])


def iter_kg_respack(nk):
    with open("dat.kg_respack") as f:
        for _ in range(nk):
            ng = int(f.readline())
            lines = [f.readline() for _ in range(ng)]
            g = np.array(" ".join(lines).split(), dtype=np.int64).reshape(ng, 3)
            yield g


# ---------------------------------------------------------------------------
# Step 4: k-point map
# ---------------------------------------------------------------------------
def kpoint_map(k_resp, k_user):
    nk = len(k_resp)
    imap = np.zeros(nk, dtype=int)
    G0 = np.zeros((nk, 3), dtype=np.int64)
    for j in range(nk):
        diff = k_user - k_resp[j]
        frac = np.abs(diff - np.round(diff)).max(axis=1)
        hit = np.where(frac < 1e-5)[0]
        if len(hit) != 1:
            die("RESPACK k-point %d %s matches %d of your k-points (need exactly 1)"
                % (j + 1, k_resp[j], len(hit)))
        imap[j] = hit[0]
        G0[j] = np.round(diff[hit[0]]).astype(np.int64)
    if len(set(imap.tolist())) != nk:
        die("k-point map is not one-to-one")
    return imap, G0


def _keys(g):
    o, m = 2048, 4096
    return ((g[:, 0] + o) * m + (g[:, 1] + o)) * m + (g[:, 2] + o)


# ---------------------------------------------------------------------------
# Steps 5-7: dir-wan
# ---------------------------------------------------------------------------
def write_dir_wan(save_dir, c, imap, G0, nkm_user, low, ndimwin):
    nk = c["num_kpts"]
    nw = c["num_wann"]
    os.mkdir("dir-wan")
    log("Step 5: writing dir-wan/dat.wan (bands read per k: %d..%d)"
        % (low.min() + 1, (low + ndimwin).max()))

    fw = open("dir-wan/dat.wan", "wb")
    write_record(fw, struct.pack("<i", nw))
    max_dev = 0.0
    t0 = time.time()
    for j, gR in enumerate(iter_kg_respack(nk)):
        i = imap[j]
        w = QEWfcH5(save_dir, i)
        g = w.miller() + G0[j]           # relabel G -> G + G0
        if gR.shape[0] != g.shape[0] or gR.shape[0] != nkm_user[i]:
            die("RESPACK k %d: %d G-vectors in dat.kg_respack, %d in wfc%d.hdf5"
                % (j + 1, gR.shape[0], g.shape[0], i + 1))
        key = _keys(g)
        order = np.argsort(key)
        pos = np.searchsorted(key, _keys(gR), sorter=order)
        pos = np.clip(pos, 0, len(key) - 1)
        idx = order[pos]
        if not np.array_equal(key[idx], _keys(gR)):
            die("RESPACK k %d: G-sets differ (wfc%d.hdf5 shifted by %s)" % (j + 1, i + 1, G0[j]))
        C = w.bands(low[i], low[i] + ndimwin[i])  # (ndimwin, npw)
        w.close()
        Ct = (C[:, idx].T @ unt_matrix(c, i))      # (npw_R, nw)
        S = Ct.conj().T @ Ct
        max_dev = max(max_dev, np.abs(S - np.eye(nw)).max())
        write_record(fw, np.ascontiguousarray(Ct.T).astype("<c16").tobytes())
        log("  RESPACK k %3d <- your k %3d  G0=(%2d,%2d,%2d)  npw=%d  (%.1fs)"
            % (j + 1, i + 1, G0[j][0], G0[j][1], G0[j][2], len(idx), time.time() - t0))
    fw.close()

    log("Step 6: writing dir-wan/dat.umat, dat.ns-nb, dat.wan-center")
    with open("dir-wan/dat.umat", "w") as f:
        f.write("%12d\n" % nw)
        for j in range(nk):
            U = unt_matrix(c, imap[j])
            for ib in range(U.shape[0]):
                f.write(" ".join("(%.16E,%.16E)" % (z.real, z.imag) for z in U[ib]) + "\n")
    with open("dir-wan/dat.ns-nb", "w") as f:
        for j in range(nk):
            f.write("%12d%12d\n" % (low[imap[j]], ndimwin[imap[j]]))
    with open("dir-wan/dat.wan-center", "w") as f:
        f.write("#Wannier center\n#1:x, 2:y, 3:z (in xyz coord)\n")
        for iw in range(nw):
            f.write("".join("%20.10f" % (x / BOHR) for x in c["wannier_centres"][:, iw]) + "\n")

    log("Step 7: max |<w_m(k)|w_n(k)> - delta_mn| over all k = %.3e" % max_dev)
    log("        (should be ~1e-12 for norm-conserving PPs; USPP/PAW: overlap without S)")
    log("        This only tests orthonormality; it does not prove the k-point map or band offset.")


# ---------------------------------------------------------------------------
def main():
    global LOG
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qe-save", required=True, help="<outdir>/<prefix>.save of the full-grid NSCF")
    p.add_argument("--chk", required=True, help="Wannier90 seedname.chk (unformatted)")
    p.add_argument("--gen-mk", required=True, help="path to gen_mk.x of wan2respack")
    p.add_argument("--keep-bands", default="all",
                   help="bands written to dir-wfn: 'all' (default), N, or 'auto' (only up to the top of "
                        "the Wannier window: no empty bands, not suitable for calc_chiqw)")
    p.add_argument("--no-dat-wfn", action="store_true", help="do not write dir-wfn/dat.wfn")
    p.add_argument("--skip-dir-wfn", action="store_true",
                   help="reuse existing dir-wfn/, dat.sample_mk, dat.kg_respack (steps 1-2 skipped)")
    p.add_argument("--band-block", type=int, default=64, help="bands per HDF5 read in step 1")
    a = p.parse_args()

    save_dir = os.path.abspath(a.qe_save)
    gen_mk = os.path.abspath(a.gen_mk)
    if os.path.exists("dir-wan"):
        sys.exit("ERROR: dir-wan/ exists; move it away first")
    if not a.skip_dir_wfn and os.path.exists("dir-wfn"):
        sys.exit("ERROR: dir-wfn/ exists; move it away or use --skip-dir-wfn")
    LOG = open("LOG.w90reuse", "w")

    log("Step 3: reading %s" % a.chk)
    c = read_chk(a.chk)
    nex_lower, low, ndimwin = chk_band_offsets(c)
    log("  num_wann=%d num_bands=%d disentangled=%s num_kpts=%d excluded=%d (below window: %d)"
        % (c["num_wann"], c["num_bands"], c["have_disentangled"], c["num_kpts"],
           c["num_exclude_bands"], nex_lower))

    d = read_qe_xml(save_dir)
    log("  QE: num_k=%d nbnd=%d ecutwfc=%g Ha" % (d["num_k"], d["num_b"], d["Ecut"]))
    if d["num_k"] != c["num_kpts"]:
        die("QE has %d k-points, chk has %d" % (d["num_k"], c["num_kpts"]))
    if np.abs(d["k_crys"] - c["kpt_latt"]).max() > 1e-5:
        die("k-points in QE XML and seedname.chk differ (order or values)")
    if np.abs(d["A"] * BOHR - c["real_lattice"]).max() > 1e-4:
        die("lattice mismatch between QE and seedname.chk")
    n_sym = d["ftau"].shape[1]
    if n_sym != 1:
        die("QE run has nsym=%d; this workflow needs nosym=.true. (nsym=1)" % n_sym)
    top = int((low + ndimwin).max())
    if top > d["num_b"]:
        die("Wannier window reaches band %d but QE has only %d bands" % (top, d["num_b"]))

    if a.keep_bands == "auto":
        nb_keep = top
    elif a.keep_bands == "all":
        nb_keep = d["num_b"]
    else:
        nb_keep = int(a.keep_bands)
        if not top <= nb_keep <= d["num_b"]:
            die("--keep-bands must be between %d and %d" % (top, d["num_b"]))

    if c["have_disentangled"]:
        log("  NOTE: disentangled bands: dat.umat at time-reversed k-points is in the NSCF band gauge,")
        log("        not RESPACK's conj(psi(k)) gauge (see notes in the header of this script)")

    if a.skip_dir_wfn:
        log("Steps 1-2 skipped (--skip-dir-wfn)")
    else:
        if nb_keep < d["num_b"]:
            log("  WARNING: dir-wfn keeps bands 1..%d of %d (Wannier window ends at %d)."
                % (nb_keep, d["num_b"], top))
            log("           calc_chiqw will only sum over these bands; the cRPA screening is")
            log("           incomplete unless enough empty bands are included.")
        write_dir_wfn(save_dir, d, nb_keep, not a.no_dat_wfn, a.band_block)
        run_gen_mk(gen_mk)

    k_user, A, nkm_user, nsym = read_dir_wfn_meta()
    if nsym != 1:
        die("dir-wfn/dat.symmetry has nsym=%d, expected 1" % nsym)
    k_resp = read_sample_mk()
    if len(k_resp) != c["num_kpts"]:
        die("gen_mk.x produced %d k-points, chk has %d" % (len(k_resp), c["num_kpts"]))
    log("Step 4: mapping RESPACK k-points to yours")
    imap, G0 = kpoint_map(k_resp, k_user)
    nsame = int(np.sum((imap == np.arange(len(imap))) & (np.abs(G0).sum(axis=1) == 0)))
    log("  %d of %d points coincide without re-indexing" % (nsame, len(imap)))

    write_dir_wan(save_dir, c, imap, G0, nkm_user, low, ndimwin)
    log("Done.")


if __name__ == "__main__":
    main()
