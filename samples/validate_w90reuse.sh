#!/bin/bash --login
#
# End-to-end validation of w90reuse.py on SrVO3 (6x6x6, 3 t2g Wannier functions).
#
#   path A (reference): stock wan2respack logic. NSCF on RESPACK's own k list,
#                       gen_wan.x, RESPACK on the symmetry-reduced dir-wfn.
#   path B (tested):    NSCF with nosym on a kmesh.pl-style grid (0 <= k < 1),
#                       Wannier90 on it, w90reuse.py, RESPACK.
#
# Both use the same SCF density and the same .win (num_iter = 0, i.e. projected
# Wannier functions, so that A and B define the same functions independent of
# the k-point order). At the end the RESPACK interaction files are compared.
# The result is collected in $RUN/REPORT.txt.
#
# Submit from anywhere:  sbatch validate_w90reuse.sh
#
#SBATCH -J w90reuse_val
#SBATCH -p draco
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --mem=120GB

export OMP_PLACES=cores
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

module purge
mpsd-modules 25c $MPSD_MICROARCH
module load gcc
module load cmake openmpi elpa elpa-openmp libxc spglib fftw hdf5

# ----------------------------------------------------------------- settings
QE_DIR=~/software/qe-7.3.1/build_mpi_gnu
W90_DIR=~/software/wannier90-3.1.0
RESPACK_DIR=~/software/respack/build_gnu-install
W2R_DIR=~/software/wan2respack/build_gnu-install     # gen_mk.x, gen_wan.x
W2R_SRC=~/software/wan2respack                       # repository (scripts, samples)

PYTHON=python3            # must provide numpy and h5py (load your module / venv above)
PAR="srun"                                           # MPI launcher, all tasks
SER="srun --nodes=1 --ntasks=1"                      # one task
NPOOL=4

RUN=${SLURM_SUBMIT_DIR:-$PWD}/w90reuse_validation
# ---------------------------------------------------------------------------

set -eo pipefail

PW=$QE_DIR/bin/pw.x
PW2WAN=$QE_DIR/bin/pw2wannier90.x
W90=$W90_DIR/wannier90.x
CHIQW=$RESPACK_DIR/bin/calc_chiqw
W3D=$RESPACK_DIR/bin/calc_w3d
J3D=$RESPACK_DIR/bin/calc_j3d
GEN_MK=$W2R_DIR/bin/gen_mk.x
GEN_WAN=$W2R_DIR/bin/gen_wan.x
PYDIR=$W2R_SRC/util/wan2respack
SAMPLE=$W2R_SRC/samples/SrVO3.sc.666
SEED=SrVO3

for f in $PW $PW2WAN $W90 $CHIQW $W3D $J3D $GEN_MK $GEN_WAN \
         $PYDIR/w90reuse.py $PYDIR/check_w90reuse.py $SAMPLE/inputs/$SEED.scf.in; do
    [ -e "$f" ] || { echo "ERROR: $f not found, adjust the settings block"; exit 1; }
done
$PYTHON -c "import numpy, h5py" || { echo "ERROR: $PYTHON lacks numpy or h5py"; exit 1; }

if [ -e "$RUN" ]; then echo "ERROR: $RUN exists, move it away"; exit 1; fi
mkdir -p "$RUN"/{scf,A,B}
cd "$RUN"
REPORT=$RUN/REPORT.txt
PP=$SAMPLE/PP

# ----------------------------------------------------------------- helpers
cat > tools.py <<'EOF'
import os, re, sys
cmd = sys.argv[1]

def klist(fname):
    return [ln.split()[:3] for ln in open(fname) if len(ln.split()) >= 3]

if cmd == "kmesh":                      # same order and range as kmesh.pl
    n1, n2, n3 = map(int, sys.argv[2:5])
    for i in range(n1):
        for j in range(n2):
            for k in range(n3):
                print("%16.12f%16.12f%16.12f" % (i / n1, j / n2, k / n3))

elif cmd == "nscf":                     # reference nscf input + explicit k list, nosym
    out = []
    for ln in open(sys.argv[2]):
        if "K_POINTS" in ln:
            break
        out.append(ln)
        if "&system" in ln.lower():
            out.append("    nosym = .true.\n")
    ks = klist(sys.argv[3])
    out.append("K_POINTS {crystal}\n%d\n" % len(ks))
    out += ["%s %s %s 1\n" % tuple(k) for k in ks]
    sys.stdout.write("".join(out))

elif cmd == "win":                      # reference win, num_iter = 0, explicit k list
    txt = open(sys.argv[2]).read()
    txt, n = re.subn(r"(?m)^\s*num_iter\s*[=:].*$", "num_iter = 0", txt)
    if n == 0:
        txt += "\nnum_iter = 0\n"
    ks = klist(sys.argv[3])
    txt += "\nbegin kpoints\n" + "".join("%s %s %s\n" % tuple(k) for k in ks) + "end kpoints\n"
    sys.stdout.write(txt)

elif cmd == "dirwfn":                   # qe2respack.py equivalent for HDF5 wavefunctions
    sys.path.insert(0, sys.argv[3])
    import w90reuse as wr
    d = wr.read_qe_xml(os.path.abspath(sys.argv[2]))
    wr.write_dir_wfn(os.path.abspath(sys.argv[2]), d, d["num_b"], True, 64)

elif cmd == "compare":                  # numeric comparison of RESPACK output files
    a, b = sys.argv[2:4]
    def num(t):
        try:
            return float(t.replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
    found = False
    for d in ("dir-intW", "dir-intJ", "dir-model"):
        if not (os.path.isdir(os.path.join(a, d)) and os.path.isdir(os.path.join(b, d))):
            print("%-28s missing in A or B" % d)
            continue
        for fn in sorted(os.listdir(os.path.join(a, d))):
            fa, fb = os.path.join(a, d, fn), os.path.join(b, d, fn)
            if not os.path.isfile(fa):
                continue
            if not os.path.isfile(fb):
                print("%-28s missing in B" % (d + "/" + fn)); continue
            if os.path.getsize(fa) > 2e8:
                print("%-28s skipped (large)" % (d + "/" + fn)); continue
            la = open(fa, errors="replace").read().split("\n")
            lb = open(fb, errors="replace").read().split("\n")
            found = True
            if len(la) != len(lb):
                print("%-28s DIFFERENT NUMBER OF LINES (%d vs %d)" % (d + "/" + fn, len(la), len(lb))); continue
            nnum = ntext = 0; maxd = maxv = 0.0; where = 0
            for il, (x, y) in enumerate(zip(la, lb)):
                tx, ty = x.split(), y.split()
                if len(tx) != len(ty):
                    ntext += 1; continue
                for p, q in zip(tx, ty):
                    u, v = num(p), num(q)
                    if u is None or v is None:
                        ntext += (p != q)
                    else:
                        nnum += 1; maxv = max(maxv, abs(u))
                        if abs(u - v) > maxd:
                            maxd, where = abs(u - v), il + 1
            print("%-28s numbers=%-8d max|A|=%-12.6g max|A-B|=%-10.3e (line %d)  non-numeric diffs=%d"
                  % (d + "/" + fn, nnum, maxv, maxd, where, ntext))
    if not found:
        print("NO COMMON OUTPUT FILES FOUND")
EOF

clean_pw() {   # sample pw.x input -> local paths, without obsolete keywords
    sed -e "s|pseudo_dir *=.*|pseudo_dir = '$PP/'|" -e "s|outdir *=.*|outdir = './work'|" \
        -e '/wf_collect/d' -e '/tstress/d' -e '/tprnfor/d' "$1"
}

wannierise() {  # $1 = file with the k list; needs $SEED.nscf_full.in prepared from it
    $PYTHON ../tools.py win $SAMPLE/inputs/$SEED.win.ref "$1" > $SEED.win
    $PAR $PW -nk $NPOOL -i $SEED.nscf_full.in > $SEED.nscf_full.out
    $SER $W90 -pp $SEED
    sed -e "s|outdir *=.*|outdir = './work/'|" $SAMPLE/inputs/$SEED.pw2wan.in > $SEED.pw2wan.in
    $PAR $PW2WAN -i $SEED.pw2wan.in > $SEED.pw2wan.out
    $SER $W90 $SEED
}

run_respack() {
    cp $SAMPLE/inputs/respack.in .
    $PAR $CHIQW < respack.in > LOG.chiqw
    $SER --cpus-per-task=${SLURM_CPUS_PER_TASK:-1} $W3D < respack.in > LOG.w3d
    $SER --cpus-per-task=${SLURM_CPUS_PER_TASK:-1} $J3D < respack.in > LOG.j3d
}

stamp() { echo "[$(date +%H:%M:%S)] $*"; }

# ----------------------------------------------------------------- SCF
stamp "SCF"
cd "$RUN/scf"
clean_pw $SAMPLE/inputs/$SEED.scf.in > $SEED.scf.in
$PAR $PW -nk $NPOOL -i $SEED.scf.in > $SEED.scf.out
cp -r work ../A/work
cp -r work ../B/work

# ----------------------------------------------------------------- path A
cd "$RUN/A"
stamp "A: NSCF on the irreducible grid"
clean_pw $SAMPLE/inputs/$SEED.nscf.in > $SEED.nscf.in
$PAR $PW -nk $NPOOL -i $SEED.nscf.in > $SEED.nscf.out
$PYTHON ../tools.py dirwfn work/$SEED.save $PYDIR > LOG.dirwfn_irr
$GEN_MK
[ -s dat.kg_respack ] || { echo "ERROR: gen_mk.x failed in A (see A/LOG.mk)"; exit 1; }

stamp "A: NSCF on dat.sample_mk, Wannier90"
tail -n +2 dat.sample_mk > klist
$PYTHON ../tools.py nscf $SEED.nscf.in klist > $SEED.nscf_full.in
wannierise klist

stamp "A: gen_wan.x"
mv dir-wfn dir-wfn-irr
$PYTHON ../tools.py dirwfn work/$SEED.save $PYDIR > LOG.dirwfn_full
mkdir dir-wan
$GEN_WAN $SEED
[ -s dir-wan/dat.wan ] || { echo "ERROR: gen_wan.x failed in A (see A/LOG.genwan)"; exit 1; }
$PYTHON $PYDIR/check_w90reuse.py --chk $SEED.chk --nnkp $SEED.nnkp > LOG.check 2>&1 || true
mv dir-wfn dir-wfn-full
mv dir-wfn-irr dir-wfn

stamp "A: RESPACK"
run_respack

# ----------------------------------------------------------------- path B
cd "$RUN/B"
stamp "B: NSCF on the kmesh.pl-style grid, Wannier90"
clean_pw $SAMPLE/inputs/$SEED.nscf.in > $SEED.nscf.in
$PYTHON ../tools.py kmesh 6 6 6 > klist
$PYTHON ../tools.py nscf $SEED.nscf.in klist > $SEED.nscf_full.in
wannierise klist

stamp "B: w90reuse.py"
$PYTHON $PYDIR/w90reuse.py --qe-save work/$SEED.save --chk $SEED.chk --gen-mk $GEN_MK > LOG.w90reuse.stdout
$PYTHON $PYDIR/check_w90reuse.py --chk $SEED.chk --nnkp $SEED.nnkp > LOG.check 2>&1 || true

stamp "B: RESPACK"
run_respack

# ----------------------------------------------------------------- report
cd "$RUN"
{
    echo "==== w90reuse validation, $(date) ===="
    echo
    echo "---- A (stock gen_wan.x): check_w90reuse.py ----"
    cat A/LOG.check
    echo
    echo "---- B (w90reuse.py): check_w90reuse.py ----"
    cat B/LOG.check
    echo
    echo "---- B: w90reuse.py summary ----"
    grep -E "num_wann|coincide|Step 7|WARNING|NOTE" B/LOG.w90reuse || true
    echo
    echo "---- Wannier90 spreads (A | B) ----"
    paste <(grep -A4 "Final State" A/$SEED.wout) <(grep -A4 "Final State" B/$SEED.wout) || true
    echo
    echo "---- RESPACK outputs, A vs B ----"
    $PYTHON tools.py compare A B
    for f in dir-intW/dat.Vmat dir-intW/dat.Wmat dir-intJ/dat.Xmat dir-intJ/dat.Jmat; do
        if [ -f A/$f ] && [ -f B/$f ]; then
            echo
            echo "---- head of $f (A | B) ----"
            paste <(head -14 A/$f) <(head -14 B/$f)
        fi
    done
} > "$REPORT" 2>&1

stamp "done, see $REPORT"
cat "$REPORT"
