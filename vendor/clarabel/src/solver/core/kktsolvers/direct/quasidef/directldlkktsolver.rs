#![allow(non_snake_case)]

use super::ldlsolvers::config::LDLConfiguration;
use super::*;
use crate::solver::core::kktsolvers::{HasLinearSolverInfo, KKTSolver, LinearSolverInfo};
use crate::solver::core::{cones::*, CoreSettings};
use crate::utils::handoff::run_two;
use std::iter::zip;

// -------------------------------------
// KKTSolver using direct LDL factorisation
// -------------------------------------

// We require Send/Sync here to allow pyo3 builds to share
// solver objects between threads.

pub(crate) type BoxedDirectLDLSolver<T> = Box<dyn DirectLDLSolver<T> + Send + Sync>;

// Vectors needed for one KKT solve with iterative refinement.
struct SolveWorkspace<T> {
    // Left and right hand sides for solves
    x: Vec<T>,
    b: Vec<T>,

    // internal workspace for IR scheme
    // (the primary one doubles as workspace for static offsetting of KKT)
    work1: Vec<T>,
    work2: Vec<T>,
}

impl<T: FloatT> SolveWorkspace<T> {
    fn new(dim: usize) -> Self {
        Self {
            x: vec![T::zero(); dim],
            b: vec![T::zero(); dim],
            work1: vec![T::zero(); dim],
            work2: vec![T::zero(); dim],
        }
    }
}

// Smallest KKT dimension for which the two solves of `solve_two` are
// handed to separate threads.  Purely a performance threshold: results
// do not depend on whether the solves run concurrently.
const PARALLEL_SOLVE_MIN_DIM: usize = 6000;

pub struct DirectLDLKKTSolver<T> {
    // problem dimensions
    m: usize,
    n: usize,
    p: usize,

    // vectors for the (primary) solve
    ws: SolveWorkspace<T>,

    // vectors for the second system of `solve_two`,
    // allocated on first use
    ws2: Option<SolveWorkspace<T>>,

    // KKT mapping from problem data to KKT
    map: LDLDataMap,

    // map.Hsblocks and map.diag_full translated to the internal
    // indexing of the ldlsolver, if it supports that
    Hsblocks_mapped: Option<Vec<usize>>,
    diag_full_mapped: Option<Vec<usize>>,

    // the expected signs of D in KKT = LDL^T
    dsigns: Vec<i8>,

    // a vector for storing the entries of Hs blocks
    // on the KKT matrix block diagonal
    Hsblocks: Vec<T>,

    // unpermuted KKT matrix
    KKT: CscMatrix<T>,

    // triangular storage shape for KKT
    KKTuplo: MatrixTriangle,

    // the direct linear LDL solver
    ldlsolver: BoxedDirectLDLSolver<T>,

    // the diagonal regularizer currently applied
    diagonal_regularizer: T,

    // Data for solving in the coordinates of the LDL solver's permuted
    // KKT matrix.  When this is present, the vectors x and b (and the
    // IR workspace) of ws and ws2 hold their values in permuted order, i.e.
    // position i holds the element perm[i] of the corresponding KKT vector.
    // None if the LDL solver does not expose a permutation or if the
    // dimensions do not fit 32 bit indices.
    permuted: Option<PermutedSolve>,

    // values of the terms of the residual computation in permuted
    // coordinates (see PermutedSolve), and a record of which of them
    // are out of date with respect to the values of KKT
    refine_vals: Vec<T>,
    refine_vals_stale: StaleValues,
}

// Which values of the KKT matrix have been modified since
// the residual term values were last loaded from them
#[derive(Clone, Copy, PartialEq, Debug)]
enum StaleValues {
    // none
    None,
    // possibly any of those outside the P and A data blocks
    NonData,
    // possibly any
    All,
}

impl<T> DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    pub fn new(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        cones: &CompositeCone<T>,
        m: usize,
        n: usize,
        settings: &CoreSettings<T>,
    ) -> Self {
        // get a constructor for the LDL solver we should use,
        // and also the matrix shape it requires
        let (kktshape, ldl_ctor) = T::get_ldlsolver_config(settings);

        //construct a KKT matrix of the right shape
        let (KKT, map) = assemble_kkt_matrix(P, A, cones, kktshape);

        //Need this many extra variables for sparse cones
        let p = map.sparse_maps.pdim();

        // LHS/RHS/work for iterative refinement
        let ws = SolveWorkspace::new(n + m + p);

        // the expected signs of D in LDL
        let mut dsigns = vec![1_i8; n + m + p];
        _fill_signs(&mut dsigns, m, n, &map);

        // updates to the diagonal of KKT will be
        // assigned here before updating matrix entries
        let Hsblocks = allocate_kkt_Hsblocks::<T, T>(cones);

        let diagonal_regularizer = T::zero();

        // now make the LDL linear solver engine
        // final argument is None, since it is only
        // used by the Auto solver type to pass on
        // AMD ordering vectors to its selected solver
        // If using a solver directly and no ordering is
        // provided, the solver finds one for itself
        let ldlsolver = ldl_ctor(&KKT, &dsigns, settings, None);

        // the sparsity pattern of KKT and the permutation of the LDL
        // solver are fixed from here on.  Only values are ever updated
        let permuted = ldlsolver
            .permutation()
            .and_then(|perm| PermutedSolve::new(&KKT, perm, &[&map.P, &map.A]));
        let refine_vals = vec![T::zero(); permuted.as_ref().map_or(0, |p| p.num_terms())];
        let refine_vals_stale = StaleValues::All;
        let Hsblocks_mapped = ldlsolver.map_indices(&map.Hsblocks);
        let diag_full_mapped = ldlsolver.map_indices(&map.diag_full);

        Self {
            m,
            n,
            p,
            ws,
            ws2: None,
            map,
            Hsblocks_mapped,
            diag_full_mapped,
            dsigns,
            Hsblocks,
            KKT,
            KKTuplo: kktshape,
            ldlsolver,
            diagonal_regularizer,
            permuted,
            refine_vals,
            refine_vals_stale,
        }
    }
}

impl<T> HasLinearSolverInfo for DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    fn linear_solver_info(&self) -> LinearSolverInfo {
        self.ldlsolver.linear_solver_info()
    }
}

impl<T> KKTSolver<T> for DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    fn update(&mut self, cones: &CompositeCone<T>, settings: &CoreSettings<T>) -> bool {
        // Values of KKT change below, but none of those in the P and A
        // data blocks: only the cone blocks (map.Hsblocks) and the sparse
        // expansion entries (map.sparse_maps) are assigned new values, while
        // regularize_and_refactor either leaves KKT untouched or restores
        // every value that it modifies.
        if self.refine_vals_stale == StaleValues::None {
            self.refine_vals_stale = StaleValues::NonData;
        }

        let map = &self.map;

        // Set the elements the W^tW blocks in the KKT matrix.
        cones.get_Hs(&mut self.Hsblocks);

        let (values, index) = (&mut self.Hsblocks, &map.Hsblocks);
        // change signs to get -W^TW
        match &self.Hsblocks_mapped {
            Some(mapped) => {
                values.negate();
                _update_values_KKT(&mut self.KKT, index, values);
                self.ldlsolver.update_values_mapped(mapped, values);
            }
            None => {
                values.negate();
                _update_values(&mut self.ldlsolver, &mut self.KKT, index, values);
            }
        }

        let mut sparse_map_iter = map.sparse_maps.iter();
        let ldl = &mut self.ldlsolver;
        let KKT = &mut self.KKT;

        for cone in cones.iter() {
            if cone.is_sparse_expandable() {
                let sc = cone.to_sparse_expansion().unwrap();
                let thismap = sparse_map_iter.next().unwrap();
                sc.csc_update_sparsecone(thismap, ldl, KKT, _update_values, _scale_values);
            }
        }

        self.regularize_and_refactor(settings)
    }

    fn setrhs(&mut self, rhsx: &[T], rhsz: &[T]) {
        let dims = (self.m, self.n, self.p);
        _setrhs(self.permuted.as_ref(), &mut self.ws.b, rhsx, rhsz, dims);
    }

    fn solve(
        &mut self,
        lhsx: Option<&mut [T]>,
        lhsz: Option<&mut [T]>,
        settings: &CoreSettings<T>,
    ) -> bool {
        let is_success = if self.permuted.is_some() {
            if settings.iterative_refinement_enable {
                self.refresh_refine_vals();
            }
            let permuted = self.permuted.as_ref().unwrap();
            let ldl = &*self.ldlsolver;
            _solve_permuted(permuted, ldl, &self.refine_vals, &mut self.ws, settings)
        } else {
            let ws = &mut self.ws;
            self.ldlsolver.solve(&self.KKT, &mut ws.x, &mut ws.b);

            if settings.iterative_refinement_enable {
                self.iterative_refinement_generic(settings)
            } else {
                self.ws.x.is_finite()
            }
        };

        if is_success {
            let dims = (self.m, self.n);
            _getlhs(self.permuted.as_ref(), &self.ws.x, lhsx, lhsz, dims);
        }

        is_success
    }

    fn solve_two(
        &mut self,
        rhs_a: (&[T], &[T]),
        lhs_a: (Option<&mut [T]>, Option<&mut [T]>),
        rhs_b: (&[T], &[T]),
        lhs_b: (Option<&mut [T]>, Option<&mut [T]>),
        settings: &CoreSettings<T>,
    ) -> (bool, bool) {
        if self.permuted.is_none() {
            // the LDL solver needs exclusive access: one after the other
            self.setrhs(rhs_a.0, rhs_a.1);
            let ok_a = self.solve(lhs_a.0, lhs_a.1, settings);
            self.setrhs(rhs_b.0, rhs_b.1);
            let ok_b = self.solve(lhs_b.0, lhs_b.1, settings);
            return (ok_a, ok_b);
        }

        // Bring the cached residual terms up to date before they are
        // shared.  Nothing modifies KKT or the factors until both solves
        // are complete, since `self` is exclusively borrowed here.
        if settings.iterative_refinement_enable {
            self.refresh_refine_vals();
        }

        let (m, n, p) = (self.m, self.n, self.p);
        let dim = n + m + p;

        let permuted = self.permuted.as_ref().unwrap();
        let ws_a = &mut self.ws;
        let ws_b = self.ws2.get_or_insert_with(|| SolveWorkspace::new(dim));

        _setrhs(Some(permuted), &mut ws_a.b, rhs_a.0, rhs_a.1, (m, n, p));
        _setrhs(Some(permuted), &mut ws_b.b, rhs_b.0, rhs_b.1, (m, n, p));

        let ldl = &*self.ldlsolver;
        let vals = &self.refine_vals[..];

        // Each solve reads only the factors, the pattern data and the
        // residual term values, and writes only its own workspace, so the
        // two can run on different threads and still execute exactly the
        // scalar operation sequence of a lone `solve`.
        let solve_one =
            |ws: &mut SolveWorkspace<T>| _solve_permuted(permuted, ldl, vals, ws, settings);

        // Opt-in only (`max_threads >= 2`): the hand-off creates the global
        // rayon pool on first use, and the helper thread computes under its
        // own floating-point control state rather than the caller's.
        let run_parallel = settings.max_threads >= 2
            && dim >= PARALLEL_SOLVE_MIN_DIM
            && rayon::current_num_threads() > 1;

        let (ok_a, ok_b);
        if run_parallel {
            // The second solve goes to a pool thread if one takes it in
            // time, and is otherwise done here after the first.
            let mut ok_b_slot = false;
            {
                let ok_b_ref = &mut ok_b_slot;
                let ws_a_ref = &mut *ws_a;
                let ws_b_ref = &mut *ws_b;
                let solve_one = &solve_one;
                ok_a = run_two(
                    move || solve_one(ws_a_ref),
                    move || *ok_b_ref = solve_one(ws_b_ref),
                );
            }
            ok_b = ok_b_slot;
        } else {
            ok_a = solve_one(ws_a);
            ok_b = solve_one(ws_b);
        }

        if ok_a {
            _getlhs(Some(permuted), &ws_a.x, lhs_a.0, lhs_a.1, (m, n));
        }
        if ok_b {
            _getlhs(Some(permuted), &ws_b.x, lhs_b.0, lhs_b.1, (m, n));
        }

        (ok_a, ok_b)
    }

    fn update_P(&mut self, P: &CscMatrix<T>) {
        self.refine_vals_stale = StaleValues::All;
        _update_values(&mut self.ldlsolver, &mut self.KKT, &self.map.P, &P.nzval);
    }

    fn update_A(&mut self, A: &CscMatrix<T>) {
        self.refine_vals_stale = StaleValues::All;
        _update_values(&mut self.ldlsolver, &mut self.KKT, &self.map.A, &A.nzval);
    }
}

impl<T> DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    // extra helper functions, not required for KKTSolver trait
    fn regularize_and_refactor(&mut self, settings: &CoreSettings<T>) -> bool {
        let map = &self.map;
        let KKT = &mut self.KKT;
        let dsigns = &self.dsigns;
        let diag_kkt = &mut self.ws.work1;
        let diag_shifted = &mut self.ws.work2;
        let refactor_reads_kkt = self.ldlsolver.refactor_reads_kkt();

        if settings.static_regularization_enable {
            // hold a copy of the true KKT diagonal
            // diag_kkt .= KKT.nzval[map.diag_full];
            // and find its inf norm on the way.   As in `norm_inf`, the
            // norm is NaN if any element is NaN.   Otherwise it is the
            // largest absolute value, where the comparison below selects
            // the same value as T::max since `maxdiag` is never NaN and
            // neither operand can be a negative zero.
            let mut maxdiag = T::zero();
            let mut any_nan = false;
            let nzval = &KKT.nzval[..];
            for (d, idx) in zip(&mut *diag_kkt, &map.diag_full) {
                let v = nzval[*idx];
                *d = v;
                any_nan |= v.is_nan();
                let absv = v.abs();
                maxdiag = if absv > maxdiag { absv } else { maxdiag };
            }
            let eps = if diag_kkt.len() <= map.diag_full.len() {
                if any_nan {
                    maxdiag = T::nan();
                }
                _regularizer_from_norm(maxdiag, settings)
            } else {
                // the norm covers elements beyond those copied above
                _compute_regularizer(diag_kkt, settings)
            };

            // compute an offset version, accounting for signs
            assert_eq!(diag_shifted.len(), diag_kkt.len());
            assert_eq!(diag_shifted.len(), dsigns.len());

            for ((shift, &d), &sign) in zip(zip(&mut *diag_shifted, &*diag_kkt), dsigns) {
                *shift = if sign == 1 { d + eps } else { d - eps };
            }

            if refactor_reads_kkt {
                // overwrite the diagonal of KKT and within the ldlsolver
                _update_values(&mut self.ldlsolver, KKT, &map.diag_full, diag_shifted);
            } else {
                // the ldlsolver factors its own copy of the data, so
                // the shifted diagonal is only needed there and KKT
                // can keep its true diagonal throughout
                match &self.diag_full_mapped {
                    Some(mapped) => self.ldlsolver.update_values_mapped(mapped, diag_shifted),
                    None => self.ldlsolver.update_values(&map.diag_full, diag_shifted),
                }
            }

            // remember the value we used.  Not needed,
            // but possibly useful for debugging
            self.diagonal_regularizer = eps;
        }

        //refactor with new data
        let is_success = self.ldlsolver.refactor(KKT);

        if settings.static_regularization_enable && refactor_reads_kkt {
            // put our internal copy of the KKT matrix back the way
            // it was. Not necessary to fix the ldlsolver copy because
            // this is only needed for our post-factorization IR scheme

            _update_values_KKT(KKT, &map.diag_full, diag_kkt);
        }

        is_success
    }

    // Brings the cached term values of the residual computation up to
    // date with the values of KKT.  Requires `self.permuted`.
    fn refresh_refine_vals(&mut self) {
        let permuted = self.permuted.as_ref().unwrap();
        debug_assert!(permuted.matches(&self.KKT, self.ldlsolver.permutation()));

        // The values of KKT are only ever modified by `update`, `update_P`
        // and `update_A`, all of which record what may have changed.
        match self.refine_vals_stale {
            StaleValues::None => {}
            StaleValues::NonData => {
                permuted.load_nondata_values(&mut self.refine_vals, &self.KKT.nzval)
            }
            StaleValues::All => permuted.load_values(&mut self.refine_vals, &self.KKT.nzval),
        }
        self.refine_vals_stale = StaleValues::None;
        debug_assert!(permuted.values_are_current(&self.refine_vals, &self.KKT.nzval));
    }

    // Reference implementation of iterative refinement working directly
    // on the KKT matrix.  Only used if `self.permuted` is not available.
    fn iterative_refinement_generic(&mut self, settings: &CoreSettings<T>) -> bool {
        let ws = &mut self.ws;
        let (x, b) = (&mut ws.x, &ws.b);
        let (e, dx) = (&mut ws.work1, &mut ws.work2);

        // iterative refinement params
        let reltol = settings.iterative_refinement_reltol;
        let abstol = settings.iterative_refinement_abstol;
        let maxiter = settings.iterative_refinement_max_iter;
        let stopratio = settings.iterative_refinement_stop_ratio;

        let KKT = &self.KKT;
        let KKTsym = KKT.sym(self.KKTuplo);

        let normb = b.norm_inf();

        //compute the initial error
        let mut norme = _get_refine_error(e, b, &KKTsym, x);

        if !norme.is_finite() {
            return false;
        }

        for _ in 0..maxiter {
            if norme <= (abstol + reltol * normb) {
                //within tolerance.  Exit
                break;
            }

            let lastnorme = norme;

            //make a refinement
            self.ldlsolver.solve(KKT, dx, e);

            //prospective solution is x + dx.  Use dx space to
            // hold it for a check before applying to x
            dx.axpby(T::one(), x, T::one());

            norme = _get_refine_error(e, b, &KKTsym, dx);

            if !norme.is_finite() {
                return false;
            }

            let improved_ratio = lastnorme / norme;
            if improved_ratio < stopratio {
                //insufficient improvement.  Exit
                if improved_ratio > T::one() {
                    std::mem::swap(x, dx);
                }
                break;
            }
            std::mem::swap(x, dx);
        }
        //NB: "success" means only that we had a finite valued result
        true
    }
}

// Writes the right hand side (rhsx, rhsz, 0) of a KKT solve to b, in
// permuted coordinates if `permuted` is given.  dims = (m, n, p)
fn _setrhs<T: FloatT>(
    permuted: Option<&PermutedSolve>,
    b: &mut [T],
    rhsx: &[T],
    rhsz: &[T],
    dims: (usize, usize, usize),
) {
    let (m, n, p) = dims;

    if let Some(permuted) = permuted {
        assert_eq!(rhsx.len(), n);
        assert_eq!(rhsz.len(), m);
        permuted.scatter(b, 0, rhsx.iter().copied());
        permuted.scatter(b, n, rhsz.iter().copied());
        permuted.scatter(b, n + m, std::iter::repeat(T::zero()).take(p));
        return;
    }

    b[0..n].copy_from(rhsx);
    b[n..(n + m)].copy_from(rhsz);
    b[n + m..(n + m + p)].fill(T::zero());
}

// Reads the x and z parts of the solution vector x of a KKT solve, which
// is in permuted coordinates if `permuted` is given.  dims = (m, n)
fn _getlhs<T: FloatT>(
    permuted: Option<&PermutedSolve>,
    x: &[T],
    lhsx: Option<&mut [T]>,
    lhsz: Option<&mut [T]>,
    dims: (usize, usize),
) {
    let (m, n) = dims;

    if let Some(permuted) = permuted {
        if let Some(v) = lhsx {
            assert_eq!(v.len(), n);
            permuted.gather(v, x, 0);
        }
        if let Some(v) = lhsz {
            assert_eq!(v.len(), m);
            permuted.gather(v, x, n);
        }
        return;
    }

    if let Some(v) = lhsx {
        v.copy_from(&x[0..n]);
    }
    if let Some(v) = lhsz {
        v.copy_from(&x[n..(n + m)]);
    }
}

// Solves K x = b in permuted coordinates for the right hand side held in
// `ws.b`, leaving the solution in `ws.x`.  `vals` must hold the current
// residual term values if iterative refinement is enabled.  Everything
// except the workspace is only read, so that calls with different
// workspaces can run concurrently.  Returns false if the result is not
// finite.
fn _solve_permuted<T: FloatT>(
    permuted: &PermutedSolve,
    ldlsolver: &(dyn DirectLDLSolver<T> + Send + Sync),
    vals: &[T],
    ws: &mut SolveWorkspace<T>,
    settings: &CoreSettings<T>,
) -> bool {
    // b is held in permuted coordinates.  Solve in place
    ws.x.copy_from(&ws.b);
    ldlsolver.solve_permuted(&mut ws.x);

    if settings.iterative_refinement_enable {
        _iterative_refinement_permuted(permuted, ldlsolver, vals, ws, settings)
    } else {
        ws.x.is_finite()
    }
}

// Iterative refinement of the solution `ws.x` of `_solve_permuted`
fn _iterative_refinement_permuted<T: FloatT>(
    permuted: &PermutedSolve,
    ldlsolver: &(dyn DirectLDLSolver<T> + Send + Sync),
    vals: &[T],
    ws: &mut SolveWorkspace<T>,
    settings: &CoreSettings<T>,
) -> bool {
    // This is the scheme of `iterative_refinement_generic` with all
    // vectors held in permuted coordinates.   Every vector element is
    // computed by the same sequence of floating point operations, and
    // the norms are taken over the same sets of values.
    let (x, b) = (&mut ws.x, &ws.b);
    let (e, dx) = (&mut ws.work1, &mut ws.work2);

    // iterative refinement params
    let reltol = settings.iterative_refinement_reltol;
    let abstol = settings.iterative_refinement_abstol;
    let maxiter = settings.iterative_refinement_max_iter;
    let stopratio = settings.iterative_refinement_stop_ratio;

    let normb = b.norm_inf();

    //compute the initial error
    let mut norme = permuted.residual(e, b, vals, x);

    if !norme.is_finite() {
        return false;
    }

    for _ in 0..maxiter {
        if norme <= (abstol + reltol * normb) {
            //within tolerance.  Exit
            break;
        }

        let lastnorme = norme;

        //make a refinement.  Solves in place, so that
        //e holds the correction afterwards
        ldlsolver.solve_permuted(e);

        //prospective solution is x + e.  Use dx space to
        // hold it for a check before applying to x
        dx.waxpby(T::one(), x, T::one(), e);

        norme = permuted.residual(e, b, vals, dx);

        if !norme.is_finite() {
            return false;
        }

        let improved_ratio = lastnorme / norme;
        if improved_ratio < stopratio {
            //insufficient improvement.  Exit
            if improved_ratio > T::one() {
                std::mem::swap(x, dx);
            }
            break;
        }
        std::mem::swap(x, dx);
    }
    //NB: "success" means only that we had a finite valued result
    true
}

fn _compute_regularizer<T: FloatT>(diag_kkt: &[T], settings: &CoreSettings<T>) -> T {
    let maxdiag = diag_kkt.norm_inf();
    _regularizer_from_norm(maxdiag, settings)
}

fn _regularizer_from_norm<T: FloatT>(maxdiag: T, settings: &CoreSettings<T>) -> T {
    // Compute a new regularizer
    settings.static_regularization_constant + settings.static_regularization_proportional * maxdiag
}

//  computes e = b - Kξ, overwriting the first argument
//  and returning its norm

fn _get_refine_error<T: FloatT>(
    e: &mut [T],
    b: &[T],
    KKTsym: &Symmetric<CscMatrix<T>>,
    ξ: &mut [T],
) -> T {
    // Note that K is only triu data, so need to
    // be careful when computing the residual here

    e.copy_from(b);
    KKTsym.symv(e, ξ, -T::one(), T::one()); //#  e = b - Kξ

    e.norm_inf()
}

// -------------------------------------
// Data for solving K x = b in the coordinates of a symmetrically
// permuted KKT matrix.   A vector v is held as v' with v'[i] = v[perm[i]],
// equivalently v'[iperm[k]] = v[k].
//
// For the residual e = b - Kξ of iterative refinement, the reference
// implementation (`_get_refine_error`) copies b to e and then visits the
// entries of the triangle of K in CSC storage order, applying for the
// entry (row, col) with value Aij:
//
//     e[row] += (-1 * Aij) * ξ[col]
//     e[col] += (-1 * Aij) * ξ[row]     (only if row != col)
//
// Each of these updates is a "term" of its target element e[row] or
// e[col].  The value of an element of e depends only on its own terms and
// on the order in which they are applied, and not on how the terms of
// different elements are interleaved.   The terms are therefore stored
// grouped by target element, in their original order within each element,
// so that each element can be accumulated in one go.  Elements are in turn
// grouped by their number of terms, which gives loops of fixed length.
//
// Layout: `groups` partitions `targets` into consecutive runs of elements
// with the same number of terms.   `sources` holds, target after target,
// the index into ξ' of every term, and `entries` the position of its
// matrix value in the CSC arrays of K.  `nondata` lists the terms whose
// matrix value is not part of the problem data blocks P and A.
//
// Invariants, established by `new` and never changed afterwards (all
// fields are private and there are no mutating methods):
//   (1) every element of `targets` and of `sources` is < n
//   (2) iperm.len() == n and iperm is a permutation of 0..n
//   (3) sources.len() == entries.len(), and every element of
//       `entries` is < nnz
//   (4) every element of `nondata` is < entries.len()
// -------------------------------------
struct PermutedSolve {
    n: usize,
    nnz: usize,
    iperm: Vec<u32>,
    groups: Vec<TermGroup>,
    targets: Vec<u32>,
    sources: Vec<u32>,
    entries: Vec<u32>,
    nondata: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq)]
struct TermGroup {
    // number of terms of every target in the group
    terms: usize,
    // number of targets in the group
    targets: usize,
}

impl PermutedSolve {
    // `data` lists the positions in the CSC arrays of A of the entries
    // that belong to problem data blocks.
    //
    // Returns None if A is not square, A or perm are malformed,
    // or the dimensions do not fit into 32 bit indices
    fn new<T: FloatT>(A: &CscMatrix<T>, perm: &[usize], data: &[&[usize]]) -> Option<Self> {
        let n = A.n;
        let nnz = A.rowval.len();

        if A.m != n || A.colptr.len() != n + 1 || perm.len() != n {
            return None;
        }
        // there are at most 2 * nnz terms
        if n >= u32::MAX as usize || nnz >= (u32::MAX / 2) as usize {
            return None;
        }
        if A.colptr[0] != 0
            || A.colptr[n] != nnz
            || A.nzval.len() != nnz
            || !A.colptr.windows(2).all(|c| c[0] <= c[1])
            || !A.rowval.iter().all(|&row| row < n)
        {
            return None;
        }

        // invert the permutation, checking that it is one.
        // All values stored are < n < u32::MAX
        let mut iperm = vec![u32::MAX; n];
        for (i, &k) in perm.iter().enumerate() {
            if k >= n || iperm[k] != u32::MAX {
                return None;
            }
            iperm[k] = i as u32;
        }

        // number of terms of every (permuted) target
        let mut count = vec![0usize; n];
        for col in 0..n {
            for &row in &A.rowval[A.colptr[col]..A.colptr[col + 1]] {
                count[iperm[row] as usize] += 1;
                if row != col {
                    count[iperm[col] as usize] += 1;
                }
            }
        }

        // targets ordered by number of terms (stable, so in increasing
        // index order within a group), and the position of the first
        // term of every target
        let mut targets: Vec<u32> = (0..n as u32).collect();
        targets.sort_by_key(|&t| count[t as usize]);

        let mut groups: Vec<TermGroup> = Vec::new();
        let mut next = vec![0usize; n];
        let mut nterms = 0;
        for &t in &targets {
            let terms = count[t as usize];
            match groups.last_mut() {
                Some(group) if group.terms == terms => group.targets += 1,
                _ => groups.push(TermGroup { terms, targets: 1 }),
            }
            next[t as usize] = nterms;
            nterms += terms;
        }

        // distribute the terms in CSC storage order, which keeps
        // the terms of every target in their original order
        let mut sources = vec![0u32; nterms];
        let mut entries = vec![0u32; nterms];
        for col in 0..n {
            for k in A.colptr[col]..A.colptr[col + 1] {
                let row = A.rowval[k];
                let (r, c) = (iperm[row], iperm[col]);

                // e[row] += (-1 * Aij) * ξ[col]
                let pos = &mut next[r as usize];
                sources[*pos] = c;
                entries[*pos] = k as u32; // k < nnz < u32::MAX
                *pos += 1;

                if row != col {
                    // e[col] += (-1 * Aij) * ξ[row]
                    let pos = &mut next[c as usize];
                    sources[*pos] = r;
                    entries[*pos] = k as u32;
                    *pos += 1;
                }
            }
        }

        // terms whose matrix value is not in a data block
        let mut is_data = vec![false; nnz];
        for &k in data.iter().copied().flatten() {
            *is_data.get_mut(k)? = true;
        }
        let nondata = (0..nterms as u32) // nterms <= 2 * nnz < u32::MAX
            .filter(|&h| !is_data[entries[h as usize] as usize])
            .collect();

        Some(Self {
            n,
            nnz,
            iperm,
            groups,
            targets,
            sources,
            entries,
            nondata,
        })
    }

    // true if this was built from the pattern of A and from
    // perm (used in debug assertions only)
    fn matches<T: FloatT>(&self, A: &CscMatrix<T>, perm: Option<&[usize]>) -> bool {
        perm.and_then(|perm| Self::new(A, perm, &[]))
            .is_some_and(|other| {
                other.iperm == self.iperm
                    && other.groups == self.groups
                    && other.targets == self.targets
                    && other.sources == self.sources
                    && other.entries == self.entries
            })
    }

    // number of terms in the residual computation
    fn num_terms(&self) -> usize {
        self.entries.len()
    }

    // The factor (-1 * Aij) of every term, from the values of K.
    // This is the first product evaluated by the reference implementation
    // for each update, so only the remaining product and sum are left
    // for `residual`.
    fn load_values<T: FloatT>(&self, vals: &mut [T], nzval: &[T]) {
        assert_eq!(nzval.len(), self.nnz);
        assert_eq!(vals.len(), self.entries.len());

        let a = -T::one();
        // Safety: k < nnz == nzval.len() by (3)
        unsafe {
            for (v, &k) in zip(vals, &self.entries) {
                *v = a * *nzval.get_unchecked(k as usize);
            }
        }
    }

    // As `load_values`, but only for the terms whose matrix
    // value is not in a data block
    fn load_nondata_values<T: FloatT>(&self, vals: &mut [T], nzval: &[T]) {
        assert_eq!(nzval.len(), self.nnz);
        assert_eq!(vals.len(), self.entries.len());

        let a = -T::one();
        // Safety: h < entries.len() == vals.len() by (4), and
        // entries[h] < nnz == nzval.len() by (3)
        unsafe {
            for &h in &self.nondata {
                let k = *self.entries.get_unchecked(h as usize);
                *vals.get_unchecked_mut(h as usize) = a * *nzval.get_unchecked(k as usize);
            }
        }
    }

    // true if vals is what `load_values` would produce
    // from nzval (used in debug assertions only)
    fn values_are_current<T: FloatT>(&self, vals: &[T], nzval: &[T]) -> bool {
        let a = -T::one();
        vals.len() == self.entries.len()
            && zip(vals, &self.entries).all(|(&v, &k)| {
                let t = a * nzval[k as usize];
                v == t || (v.is_nan() && t.is_nan())
            })
    }

    // Writes values of the KKT vector v, starting from its element
    // `offset`, to their positions in the permuted vector vp
    fn scatter<T: FloatT>(&self, vp: &mut [T], offset: usize, values: impl Iterator<Item = T>) {
        assert_eq!(vp.len(), self.n);
        // Safety: iperm[k] < n == vp.len() by (2)
        unsafe {
            for (&i, v) in zip(&self.iperm[offset..], values) {
                *vp.get_unchecked_mut(i as usize) = v;
            }
        }
    }

    // Reads consecutive elements of the KKT vector v, starting from
    // its element `offset`, from the permuted vector vp
    fn gather<T: FloatT>(&self, values: &mut [T], vp: &[T], offset: usize) {
        assert_eq!(vp.len(), self.n);
        // Safety: iperm[k] < n == vp.len() by (2)
        unsafe {
            for (&i, v) in zip(&self.iperm[offset..], values) {
                *v = *vp.get_unchecked(i as usize);
            }
        }
    }

    // Computes e = b - Kξ in permuted coordinates and returns the inf-norm
    // of e.  `vals` must hold the term values produced by `load_values`
    // from the current values of K.
    //
    // Every element of e receives exactly the same sequence of floating
    // point operations as in the reference implementation: it starts
    // from the element of b (the scaling of e by 1 in symv is the identity
    // and is omitted) and adds its terms (-1 * Aij) * ξ[.] one by one in
    // CSC storage order.
    fn residual<T: FloatT>(&self, e: &mut [T], b: &[T], vals: &[T], ξ: &[T]) -> T {
        let n = self.n;
        assert_eq!(e.len(), n);
        assert_eq!(b.len(), n);
        assert_eq!(ξ.len(), n);
        assert_eq!(vals.len(), self.sources.len());

        let y = e.as_mut_ptr();
        let b = b.as_ptr();
        let x = ξ.as_ptr();

        let mut targets = self.targets.as_slice();
        let mut sources = self.sources.as_slice();
        let mut vals = vals;

        for group in &self.groups {
            let (t, s, v);
            (t, targets) = targets.split_at(group.targets);
            (s, sources) = sources.split_at(group.targets * group.terms);
            (v, vals) = vals.split_at(group.targets * group.terms);

            // Safety: t and s are subslices of `targets` and `sources`, whose
            // elements are all < n by (1), and y, b and x point to slices of
            // length n.  y comes from an exclusive borrow, so it does not
            // overlap b or x, which are only read.
            unsafe {
                match group.terms {
                    1 => Self::accumulate::<T, 1>(t, s, v, y, b, x),
                    2 => Self::accumulate::<T, 2>(t, s, v, y, b, x),
                    3 => Self::accumulate::<T, 3>(t, s, v, y, b, x),
                    4 => Self::accumulate::<T, 4>(t, s, v, y, b, x),
                    5 => Self::accumulate::<T, 5>(t, s, v, y, b, x),
                    6 => Self::accumulate::<T, 6>(t, s, v, y, b, x),
                    7 => Self::accumulate::<T, 7>(t, s, v, y, b, x),
                    8 => Self::accumulate::<T, 8>(t, s, v, y, b, x),
                    terms => Self::accumulate_any(terms, t, s, v, y, b, x),
                }
            }
        }

        e.norm_inf()
    }

    // y[t] = b[t] + Σ vals * x[sources], for each target t, with TERMS
    // terms per target that are added one by one in storage order.
    //
    // Safety: every element of `targets` and `sources` must be a valid
    // index for y, b and x, and y must not overlap b or x.
    #[inline(always)]
    unsafe fn accumulate<T: FloatT, const TERMS: usize>(
        targets: &[u32],
        sources: &[u32],
        vals: &[T],
        y: *mut T,
        b: *const T,
        x: *const T,
    ) {
        let sources = sources.chunks_exact(TERMS);
        let vals = vals.chunks_exact(TERMS);
        for ((&t, s), v) in zip(zip(targets, sources), vals) {
            // Safety: see the function's safety requirements
            unsafe {
                let mut acc = *b.add(t as usize);
                for k in 0..TERMS {
                    acc += v[k] * *x.add(s[k] as usize);
                }
                *y.add(t as usize) = acc;
            }
        }
    }

    // As `accumulate`, for any number of terms per target
    //
    // Safety: as for `accumulate`
    unsafe fn accumulate_any<T: FloatT>(
        terms: usize,
        targets: &[u32],
        sources: &[u32],
        vals: &[T],
        y: *mut T,
        b: *const T,
        x: *const T,
    ) {
        let mut pos = 0;
        for &t in targets {
            let s = &sources[pos..pos + terms];
            let v = &vals[pos..pos + terms];
            pos += terms;
            // Safety: see the function's safety requirements
            unsafe {
                let mut acc = *b.add(t as usize);
                for (&vk, &sk) in zip(v, s) {
                    acc += vk * *x.add(sk as usize);
                }
                *y.add(t as usize) = acc;
            }
        }
    }
}

// update entries of the KKT matrix using the given index into its CSC representation.
// applied to both the unpermuted matrix of the kktsolver and also to the ldlsolver
fn _update_values<T: FloatT>(
    ldlsolver: &mut BoxedDirectLDLSolver<T>,
    KKT: &mut CscMatrix<T>,
    index: &[usize],
    values: &[T],
) {
    //Update values in the KKT matrix K
    _update_values_KKT(KKT, index, values);

    // give the LDL subsolver an opportunity to update the same
    // values if needed.   This latter is useful for QDLDL since
    // it stores its own permuted copy internally
    ldlsolver.update_values(index, values);
}

fn _update_values_KKT<T: FloatT>(KKT: &mut CscMatrix<T>, index: &[usize], values: &[T]) {
    let nzval = &mut KKT.nzval[..];
    for (idx, v) in zip(index, values) {
        nzval[*idx] = *v;
    }
}

fn _scale_values<T: FloatT>(
    ldlsolver: &mut BoxedDirectLDLSolver<T>,
    KKT: &mut CscMatrix<T>,
    index: &[usize],
    scale: T,
) {
    //Update values in the KKT matrix K
    _scale_values_KKT(KKT, index, scale);

    // ...and in the LDL subsolver if needed
    ldlsolver.scale_values(index, scale);
}

//scales KKT matrix values
fn _scale_values_KKT<T: FloatT>(KKT: &mut CscMatrix<T>, index: &[usize], scale: T) {
    for idx in index.iter() {
        KKT.nzval[*idx] *= scale;
    }
}

fn _fill_signs(signs: &mut [i8], m: usize, n: usize, map: &LDLDataMap) {
    signs.fill(1);

    //flip expected negative signs of D in LDL
    signs[n..(n + m)].iter_mut().for_each(|x| *x = -*x);

    let mut p = m + n;
    // assign D signs for sparse expansion cones
    for thismap in map.sparse_maps.iter() {
        let thisp = thismap.pdim();
        signs[p..(p + thisp)].copy_from_slice(thismap.Dsigns());
        p += thisp;
    }
}
