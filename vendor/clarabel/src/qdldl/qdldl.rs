#![allow(non_snake_case)]
use crate::algebra::*;
use core::cmp::{max, min};
use derive_builder::Builder;
use std::iter::zip;
use thiserror::Error;

/// Error codes returnable from [`QDLDLFactorisation`](QDLDLFactorisation) factor operations
#[derive(Error, Debug)]
pub enum QDLDLError {
    #[error("Matrix dimension fields are incompatible")]
    /// Matrix dimension fields are incompatible
    IncompatibleDimension,
    #[error("Matrix has a zero column")]
    /// Matrix has a zero column
    EmptyColumn,
    #[error("Matrix is not upper triangular")]
    /// Matrix is not upper triangular
    NotUpperTriangular,
    /// Matrix factorization produced a zero pivot
    #[error("Matrix factorization produced a zero pivot")]
    ZeroPivot,
    #[error("Invalid permutation vector")]
    /// Invalid permutation vector supplied
    InvalidPermutation,
}

#[derive(Builder, Debug, Clone)]
#[allow(missing_docs)]
/// Required settings for [`QDLDLFactorisation`](QDLDLFactorisation)
pub struct QDLDLSettings<T: FloatT> {
    /// "dense scale" parameter for AMD ordering
    #[builder(default = "1.0")]
    pub amd_dense_scale: f64,

    /// optional user-supplied custom permutation vector for the matrix
    #[builder(default = "None", setter(strip_option))]
    pub perm: Option<Vec<usize>>,

    /// Logical factorisation only, no numerical factorisation
    #[builder(default = "false")]
    pub logical: bool,

    /// optional user-supplied signs of the diagonal elements of D in LDL^T
    #[builder(default = "None", setter(strip_option))]
    pub Dsigns: Option<Vec<i8>>,

    /// Enable regularization during factorisation
    #[builder(default = "true")]
    pub regularize_enable: bool,

    /// Regularization epsilon parameter
    #[builder(default = "(1e-12).as_T()")]
    pub regularize_eps: T,

    /// Regularization delta parameter
    #[builder(default = "(1e-7).as_T()")]
    pub regularize_delta: T,
}

impl<T> Default for QDLDLSettings<T>
where
    T: FloatT,
{
    fn default() -> QDLDLSettings<T> {
        QDLDLSettingsBuilder::<T>::default().build().unwrap()
    }
}

/// Performs $LDL^T$ factorization of a symmetric quasidefinite matrix
#[derive(Debug)]
pub struct QDLDLFactorisation<T = f64> {
    /// permutation vector
    pub perm: Vec<usize>,
    /// inverse permutation
    #[allow(dead_code)] //Unused because we call ipermute in solve instead.  Keep anyway.
    iperm: Vec<usize>,
    /// lower triangular factor L in LDL^T
    pub L: CscMatrix<T>,
    /// vector of diagonal elements of D in LDL^T
    pub D: Vec<T>,
    /// vector of reciprocal diagonal elements of D in LDL^T
    pub Dinv: Vec<T>,
    /// internal workspace data
    workspace: QDLDLWorkspace<T>,
    /// true if factorisation is symbolic only
    is_symbolic: bool,
    /// private, validated copy of the solve structure (pattern of L and
    /// the permutation).  `None` if the dimensions do not fit 32 bit indices,
    /// in which case the generic solve path is used.
    solve_pattern: Option<SolvePattern>,
}

impl<T> QDLDLFactorisation<T>
where
    T: FloatT,
{
    /// create a new LDL^T factorisation
    pub fn new(
        Ain: &CscMatrix<T>,
        opts: Option<QDLDLSettings<T>>,
    ) -> Result<QDLDLFactorisation<T>, QDLDLError> {
        //sanity check on structure
        check_structure(Ain)?;
        _qdldl_new(Ain, opts)
    }

    /// returns the number of positive eigenvalues
    pub fn positive_inertia(&self) -> usize {
        self.workspace.positive_inertia
    }
    /// returns the number of regularisation shifts
    /// that were applied during factorisation
    pub fn regularize_count(&self) -> usize {
        self.workspace.regularize_count
    }

    /// Solves Ax = b using LDL factors for A.
    /// Solves in place (x replaces b)
    pub fn solve(&mut self, b: &mut [T]) {
        // bomb if logical factorisation only
        assert!(!self.is_symbolic);

        // bomb if b is the wrong size
        assert_eq!(b.len(), self.D.len());

        let tmp = &mut self.workspace.fwork;

        if let Some(pattern) = &self.solve_pattern {
            debug_assert!(pattern.matches(&self.L.colptr, &self.L.rowval, &self.perm));
            pattern.permute(tmp, b);
            pattern.lsolve(&self.L.nzval, tmp);
            pattern.dltsolve_ipermute(&self.L.nzval, &self.Dinv, tmp, b);
            return;
        }

        // permute b
        permute(tmp, b, &self.perm);

        //solve in place with tmp as permuted RHS
        _solve(
            &self.L.colptr,
            &self.L.rowval,
            &self.L.nzval,
            &self.Dinv,
            tmp,
        );

        // inverse permutation to put unpermuted soln in b
        ipermute(b, tmp, &self.perm);
    }

    /// Solves Ax = b using LDL factors for A, writing the solution to x
    /// and leaving b untouched.   Produces exactly the same values as
    /// copying b to x and then calling [`solve`](crate::qdldl::QDLDLFactorisation::solve) on x.
    pub fn solve_to(&mut self, x: &mut [T], b: &[T]) {
        // bomb if logical factorisation only
        assert!(!self.is_symbolic);

        // bomb if x or b is the wrong size
        assert_eq!(b.len(), self.D.len());
        assert_eq!(x.len(), self.D.len());

        let tmp = &mut self.workspace.fwork;

        if let Some(pattern) = &self.solve_pattern {
            debug_assert!(pattern.matches(&self.L.colptr, &self.L.rowval, &self.perm));
            pattern.permute(tmp, b);
            pattern.lsolve(&self.L.nzval, tmp);
            pattern.dltsolve_ipermute(&self.L.nzval, &self.Dinv, tmp, x);
            return;
        }

        permute(tmp, b, &self.perm);
        _solve(
            &self.L.colptr,
            &self.L.rowval,
            &self.L.nzval,
            &self.Dinv,
            tmp,
        );
        ipermute(x, tmp, &self.perm);
    }

    /// Solves Ax = b in the coordinates of the permuted matrix, in place.
    /// On entry x must hold the permuted right hand side, i.e. `b[perm[i]]`
    /// in position i.   On exit it holds the permuted solution.  Produces
    /// exactly the values that [`solve`](crate::qdldl::QDLDLFactorisation::solve)
    /// computes before applying its inverse permutation.
    pub fn solve_permuted(&self, x: &mut [T]) {
        // bomb if logical factorisation only
        assert!(!self.is_symbolic);

        // bomb if x is the wrong size
        assert_eq!(x.len(), self.D.len());

        if let Some(pattern) = &self.solve_pattern {
            debug_assert!(pattern.matches(&self.L.colptr, &self.L.rowval, &self.perm));
            pattern.lsolve(&self.L.nzval, x);
            pattern.dltsolve(&self.L.nzval, &self.Dinv, x);
            return;
        }

        _solve(&self.L.colptr, &self.L.rowval, &self.L.nzval, &self.Dinv, x);
    }

    /// Update a subset of the values of the matrix to be (re)factored.  See [`refactor`](crate::qdldl::QDLDLFactorisation::refactor)
    ///
    pub fn update_values(&mut self, indices: &[usize], values: &[T]) {
        let nzval = &mut self.workspace.triuA.nzval; // post perm internal data
        let AtoPAPt = &self.workspace.AtoPAPt; //mapping from input matrix entries to triuA

        if self.workspace.AtoPAPt_in_bounds {
            // one value is required for every index
            for (&idx, &value) in zip(indices, values) {
                let target = AtoPAPt[idx];
                // Safety: every element of AtoPAPt was checked to be a
                // valid index into triuA.nzval when the workspace was
                // constructed (AtoPAPt_in_bounds), and neither vector
                // has been resized or had its indices modified since.
                unsafe {
                    *nzval.get_unchecked_mut(target) = value;
                }
            }
            // one value is required for every index: with too few values
            // the leading entries are written before the panic, as in the
            // checked loop below
            if values.len() < indices.len() {
                let _ = values[values.len()];
            }
        } else {
            for (i, &idx) in indices.iter().enumerate() {
                nzval[AtoPAPt[idx]] = values[i];
            }
        }
    }

    /// Translates indices into the entries of the input matrix into indices
    /// for [`update_values_mapped`](crate::qdldl::QDLDLFactorisation::update_values_mapped).
    ///
    pub fn map_indices(&self, indices: &[usize]) -> Vec<usize> {
        let AtoPAPt = &self.workspace.AtoPAPt;
        indices.iter().map(|&idx| AtoPAPt[idx]).collect()
    }

    /// Same as [`update_values`](crate::qdldl::QDLDLFactorisation::update_values), but for
    /// indices that have been translated by [`map_indices`](crate::qdldl::QDLDLFactorisation::map_indices)
    /// beforehand.  Avoids one indirection per entry when the same entries are updated repeatedly.
    ///
    pub fn update_values_mapped(&mut self, mapped: &[usize], values: &[T]) {
        let nzval = &mut self.workspace.triuA.nzval; // post perm internal data

        // one value is required for every index
        for (&idx, &value) in zip(mapped, values) {
            nzval[idx] = value;
        }
        if values.len() < mapped.len() {
            let _ = values[values.len()];
        }
    }

    /// Update a subset of the values of the matrix to be (re)factored.  See [`refactor`](crate::qdldl::QDLDLFactorisation::refactor)
    ///
    pub fn scale_values(&mut self, indices: &[usize], scale: T) {
        let nzval = &mut self.workspace.triuA.nzval; // post perm internal data
        let AtoPAPt = &self.workspace.AtoPAPt; //mapping from input matrix entries to triuA

        for &idx in indices.iter() {
            nzval[AtoPAPt[idx]] *= scale;
        }
    }

    /// Shifts a subset of the values of the matrix to be (re)factored.   The
    /// values are offset by `offset`, with `signs` a vector of +/- 1 values
    /// indicating the direction of shifts. See [`refactor`](crate::qdldl::QDLDLFactorisation::refactor)
    ///
    pub fn offset_values(&mut self, indices: &[usize], offset: T, signs: &[i8]) {
        assert_eq!(indices.len(), signs.len());

        let nzval = &mut self.workspace.triuA.nzval; // post perm internal data
        let AtoPAPt = &self.workspace.AtoPAPt; //mapping from input matrix entries to triuA

        for (&idx, &sign) in zip(indices, signs) {
            match sign.signum() {
                1 => {
                    nzval[AtoPAPt[idx]] += offset;
                }
                -1 => {
                    nzval[AtoPAPt[idx]] -= offset;
                }
                _ => {}
            }
        }
    }

    /// Refactor a matrix after its data has been modified.   See [`update_values`](crate::qdldl::QDLDLFactorisation::update_values),
    /// [`scale_values`](crate::qdldl::QDLDLFactorisation::scale_values) and [`offset_values`](crate::qdldl::QDLDLFactorisation::offset_values)
    ///
    pub fn refactor(&mut self) -> Result<(), QDLDLError> {
        // It never makes sense to call refactor for a logical
        // factorization since it will always be the same.  Calling
        // this function implies that we want a numerical factorization
        self.is_symbolic = false;
        _factor(
            &mut self.L,
            &mut self.D,
            &mut self.Dinv,
            &mut self.workspace,
            self.is_symbolic,
            false,
        )
    }

    /// Returns the number of nonzeros in A for A = LDL^T
    pub fn nnzA(&self) -> usize {
        self.workspace.triuA.nnz()
    }

    /// Returns the number of nonzeros in L for A = LDL^T
    pub fn nnzL(&self) -> usize {
        self.L.nnz()
    }
}

fn check_structure<T: FloatT>(A: &CscMatrix<T>) -> Result<(), QDLDLError> {
    if !A.is_square() {
        return Err(QDLDLError::IncompatibleDimension);
    }

    if !A.is_triu() {
        return Err(QDLDLError::NotUpperTriangular);
    }

    //Error if A doesn't have at least one entry in every column
    if !A.colptr.windows(2).all(|c| c[0] < c[1]) {
        return Err(QDLDLError::EmptyColumn);
    }

    Ok(())
}

fn _qdldl_new<T: FloatT>(
    Ain: &CscMatrix<T>,
    opts: Option<QDLDLSettings<T>>,
) -> Result<QDLDLFactorisation<T>, QDLDLError> {
    let n = Ain.nrows();

    //get default values if no options passed at all
    let opts = opts.unwrap_or_default();

    //Use AMD ordering if a user-provided ordering
    //is not supplied.   For no ordering at all, the
    //user would need to pass (0..n).collect() explicitly
    let (perm, iperm);
    if let Some(_perm) = opts.perm {
        iperm = _invperm(&_perm)?;
        perm = _perm;
    } else {
        (perm, iperm) = get_amd_ordering_cached(Ain, opts.amd_dense_scale);
    }

    //permute to (another) upper triangular matrix and store the
    //index mapping the input's entries to the permutation's entries
    let (A, AtoPAPt) = permute_symmetric(Ain, &iperm);

    // handle the (possibly permuted) vector of
    // diagonal D signs if one was specified.  Otherwise
    // otherwise all signs are positive
    let mut Dsigns = vec![1_i8; n];
    if let Some(ds) = opts.Dsigns {
        Dsigns = vec![1_i8; n];
        permute(&mut Dsigns, &ds, &perm);
    }

    // allocate workspace
    let mut workspace = QDLDLWorkspace::<T>::new(
        A,
        AtoPAPt,
        Dsigns,
        opts.regularize_enable,
        opts.regularize_eps,
        opts.regularize_delta,
    )?;

    //total nonzeros in factorization
    let sumLnz = workspace.Lnz.iter().sum();

    // allocate space for the L matrix row indices and data
    let mut L = CscMatrix::spalloc((n, n), sumLnz);

    // allocate for D and D inverse in LDL^T
    let mut D = vec![T::zero(); n];
    let mut Dinv = vec![T::zero(); n];

    // factor the matrix into A = LDL^T
    // This first pass also records the row-wise elimination pattern of L,
    // which later numerical refactorisations reuse.
    _factor(
        &mut L,
        &mut D,
        &mut Dinv,
        &mut workspace,
        opts.logical,
        true,
    )?;

    // The sparsity pattern of L is fully determined by the (immutable)
    // pattern of the permuted matrix and its elimination tree, and all of
    // it has been written by the factorisation above.  Take a private,
    // validated copy of it for use in the triangular solves.
    let solve_pattern = SolvePattern::new(&L.colptr, &L.rowval, &perm);

    Ok(QDLDLFactorisation {
        perm,
        iperm,
        L,
        D,
        Dinv,
        workspace,
        is_symbolic: opts.logical,
        solve_pattern,
    })
}

#[derive(Debug)]
struct QDLDLWorkspace<T> {
    // internal workspace data
    etree: Vec<usize>,
    Lnz: Vec<usize>,
    iwork: Vec<usize>,
    bwork: Vec<bool>,
    fwork: Vec<T>,

    // Workspace reserved for `_refactor_numeric`.  It is all zeros
    // whenever that function is not running, so it never needs to
    // be cleared (`fwork` is also used as scratch space by `solve`).
    ywork: Vec<T>,

    // true if every element of AtoPAPt is a valid index into
    // triuA.nzval.  Neither of them changes after construction.
    AtoPAPt_in_bounds: bool,

    // number of positive values in D
    positive_inertia: usize,

    // The upper triangular matrix factorisation target
    // This is the post ordering PAPt of the original data
    triuA: CscMatrix<T>,

    // mapping from entries in the triu form
    // of the original input to the post ordering
    // triu form used for the factorization
    // this can be used when modifying entries
    // of the data matrix for refactoring
    AtoPAPt: Vec<usize>,

    //regularization signs and parameters
    Dsigns: Vec<i8>,
    regularize_enable: bool,
    regularize_eps: T,
    regularize_delta: T,

    // number of regularized entries in D
    regularize_count: usize,

    // row-wise elimination pattern of L recorded by the first
    // factorisation.  `None` until then, or if the problem is too
    // large for the compact index type.
    pattern: Option<FactorPattern>,
}

// Symbolic result of the factorisation, stored row by row.
//
// For a fixed sparsity pattern of the (permuted) input matrix, every call
// to `_factor_inner` visits the same columns in the same order for each
// row k and writes the new entry of L to the same position.  Recording
// this once allows numerical refactorisations to skip the elimination
// tree traversal and all of the marker bookkeeping while performing
// exactly the same floating point operations in exactly the same order.
//
// All indices are private copies, so that the unchecked accesses in
// `_refactor_numeric` do not depend on any publicly writable field.
#[derive(Debug)]
struct FactorPattern {
    // matrix dimension
    n: usize,
    // number of nonzeros in L
    nnzL: usize,
    // number of nonzeros in the (permuted) matrix A
    nnzA: usize,
    // rowptr[k]..rowptr[k+1] indexes the entries of row k in `rows`
    rowptr: Vec<u32>,
    // entries of each row of L in elimination order
    rows: Vec<RowEntry>,
    // row indices of the columns of L, i.e. a copy of L.rowval
    Li: Vec<u32>,
    // Aptr[k]..Aptr[k+1] indexes the off-diagonal entries of column k
    // of the (permuted) matrix A in `Aoff`, in storage order
    Aptr: Vec<u32>,
    Aoff: Vec<OffDiagEntry>,
    // position in A.nzval of the diagonal entry of each column of A,
    // or NO_DIAGONAL if the column has none
    Adiag: Vec<u32>,
}

const NO_DIAGONAL: u32 = u32::MAX;

// An entry of the (permuted) matrix A above its diagonal
#[derive(Debug, Clone, Copy)]
struct OffDiagEntry {
    // position of this entry in A.nzval
    pos: u32,
    // row of this entry
    row: u32,
}

// One entry of L at position (k,col), where k is the row that owns the entry
#[derive(Debug, Clone, Copy)]
struct RowEntry {
    // column of this entry
    col: u32,
    // first position of column `col` in L, i.e. L.colptr[col]
    first: u32,
    // position of this entry in L.rowval / L.nzval
    pos: u32,
}

impl FactorPattern {
    // Checks every index once, so that `_refactor_numeric` can rely on:
    //   * n > 0 and nnzA > 0
    //   * rowptr has n+1 monotone entries, the last one equal to rows.len()
    //   * every row entry e has e.col < n and e.first <= e.pos < nnzL
    //   * Li.len() == nnzL and every element of Li is < n
    //   * Aptr has n+1 monotone entries, the last one equal to Aoff.len()
    //   * every entry a of Aoff has a.pos < nnzA and a.row < n
    //   * Adiag.len() == n and every element is either NO_DIAGONAL or < nnzA
    fn is_valid(&self) -> bool {
        let (n, nnzL, nnzA) = (self.n, self.nnzL, self.nnzA);
        let monotone = |p: &[u32]| p.windows(2).all(|w| w[0] <= w[1]);
        n > 0
            && nnzA > 0
            && self.rowptr.len() == n + 1
            && monotone(&self.rowptr)
            && self.rowptr[n] as usize == self.rows.len()
            && self
                .rows
                .iter()
                .all(|e| (e.col as usize) < n && e.first <= e.pos && (e.pos as usize) < nnzL)
            && self.Li.len() == nnzL
            && self.Li.iter().all(|&i| (i as usize) < n)
            && self.Aptr.len() == n + 1
            && monotone(&self.Aptr)
            && self.Aptr[n] as usize == self.Aoff.len()
            && self
                .Aoff
                .iter()
                .all(|a| (a.pos as usize) < nnzA && (a.row as usize) < n)
            && self.Adiag.len() == n
            && self
                .Adiag
                .iter()
                .all(|&d| d == NO_DIAGONAL || (d as usize) < nnzA)
    }
}

impl<T> QDLDLWorkspace<T>
where
    T: FloatT,
{
    pub fn new(
        triuA: CscMatrix<T>,
        AtoPAPt: Vec<usize>,
        Dsigns: Vec<i8>,
        regularize_enable: bool,
        regularize_eps: T,
        regularize_delta: T,
    ) -> Result<Self, QDLDLError> {
        let mut etree = vec![0; triuA.ncols()];
        let mut Lnz = vec![0; triuA.ncols()]; //nonzeros in each L column
        let mut iwork = vec![0; triuA.ncols() * 3];
        let bwork = vec![false; triuA.ncols()];
        let fwork = vec![T::zero(); triuA.ncols()];
        let ywork = vec![T::zero(); triuA.ncols()];
        let AtoPAPt_in_bounds = AtoPAPt.iter().all(|&i| i < triuA.nzval.len());

        // compute elimination tree using QDLDL converted code
        _etree(
            triuA.nrows(),
            &triuA.colptr,
            &triuA.rowval,
            &mut iwork,
            &mut Lnz,
            &mut etree,
        )?;

        // positive inertia count.
        let positive_inertia = 0;

        // number of regularized entries in D. None to start
        let regularize_count = 0;

        Ok(Self {
            etree,
            Lnz,
            iwork,
            bwork,
            fwork,
            ywork,
            AtoPAPt_in_bounds,
            positive_inertia,
            triuA,
            AtoPAPt,
            Dsigns,
            regularize_enable,
            regularize_eps,
            regularize_delta,
            regularize_count,
            pattern: None,
        })
    }
}

fn _factor<T: FloatT>(
    L: &mut CscMatrix<T>,
    D: &mut [T],
    Dinv: &mut [T],
    workspace: &mut QDLDLWorkspace<T>,
    logical: bool,
    record_pattern: bool,
) -> Result<(), QDLDLError> {
    if logical {
        L.nzval.fill(T::one());
        D.fill(T::one());
        Dinv.fill(T::one());
    }

    // factor using QDLDL C style converted code
    let A = &workspace.triuA;

    // Numerical refactorisation with a known pattern.  The pattern is
    // only used if the publicly accessible containers still have the
    // dimensions that it was recorded for.
    if !logical && !record_pattern {
        if let Some(pattern) = &workspace.pattern {
            if A.nzval.len() == pattern.nnzA
                && L.nzval.len() == pattern.nnzL
                && D.len() == pattern.n
                && Dinv.len() == pattern.n
                && workspace.ywork.len() == pattern.n
                && workspace.Dsigns.len() == pattern.n
            {
                workspace.positive_inertia = _refactor_numeric(
                    pattern,
                    &A.nzval,
                    &mut L.nzval,
                    D,
                    Dinv,
                    &mut workspace.ywork,
                    &workspace.Dsigns,
                    workspace.regularize_enable,
                    workspace.regularize_eps,
                    workspace.regularize_delta,
                    &mut workspace.regularize_count,
                )?;
                return Ok(());
            }
        }
    }

    let mut recorder = if record_pattern {
        PatternRecorder::new(A.n, L.rowval.len(), A.rowval.len())
    } else {
        None
    };

    let pos_d_count = _factor_inner(
        A.n,
        &A.colptr,
        &A.rowval,
        &A.nzval,
        &mut L.colptr,
        &mut L.rowval,
        &mut L.nzval,
        D,
        Dinv,
        &workspace.Lnz,
        &workspace.etree,
        &mut workspace.bwork,
        &mut workspace.iwork,
        &mut workspace.fwork,
        logical,
        &workspace.Dsigns,
        workspace.regularize_enable,
        workspace.regularize_eps,
        workspace.regularize_delta,
        &mut workspace.regularize_count,
        recorder.as_mut(),
    )?;

    workspace.positive_inertia = pos_d_count;

    if record_pattern {
        workspace.pattern = recorder.and_then(|r| r.finish(&L.rowval, &A.colptr, &A.rowval));
    }

    Ok(())
}

// Collects the row-wise elimination pattern while `_factor_inner` runs
struct PatternRecorder {
    n: usize,
    rowptr: Vec<u32>,
    rows: Vec<RowEntry>,
}

impl PatternRecorder {
    // returns None if the indices do not fit into the compact index type
    fn new(n: usize, nnzL: usize, nnzA: usize) -> Option<Self> {
        let limit = u32::MAX as usize;
        if n == 0 || n >= limit || nnzL >= limit || nnzA >= limit {
            return None;
        }
        let mut rowptr = Vec::with_capacity(n + 1);
        // row 0 of L is empty
        rowptr.push(0);
        rowptr.push(0);
        Some(Self {
            n,
            rowptr,
            rows: Vec::with_capacity(nnzL),
        })
    }

    #[inline(always)]
    fn push(&mut self, col: usize, first: usize, pos: usize) {
        self.rows.push(RowEntry {
            col: col as u32,
            first: first as u32,
            pos: pos as u32,
        });
    }

    #[inline(always)]
    fn end_row(&mut self) {
        self.rowptr.push(self.rows.len() as u32);
    }

    fn finish(self, Li: &[usize], Ap: &[usize], Ai: &[usize]) -> Option<FactorPattern> {
        let n = self.n;
        if Ap.len() != n + 1 || Ap[n] != Ai.len() || Ap.windows(2).any(|c| c[0] > c[1]) {
            return None;
        }

        // Split the columns of A the way `_factor_inner` reads them:
        // an entry on the diagonal sets D[k], where the last one wins
        // if there are several, and every other entry is scattered.
        // For the first column, only the very first entry of A is used.
        let mut Aptr = Vec::with_capacity(n + 1);
        let mut Aoff = Vec::with_capacity(Ai.len());
        let mut Adiag = vec![NO_DIAGONAL; n];
        Aptr.push(0);
        Aptr.push(0);
        Adiag[0] = 0;
        for k in 1..n {
            for pos in Ap[k]..Ap[k + 1] {
                let row = Ai[pos];
                if row == k {
                    Adiag[k] = pos as u32;
                } else {
                    Aoff.push(OffDiagEntry {
                        pos: pos as u32,
                        row: row as u32,
                    });
                }
            }
            Aptr.push(Aoff.len() as u32);
        }

        // all values are bounded by n, nnzL or nnzA, which fit in u32
        let pattern = FactorPattern {
            n,
            nnzL: Li.len(),
            nnzA: Ai.len(),
            rowptr: self.rowptr,
            rows: self.rows,
            Li: Li.iter().map(|&i| i as u32).collect(),
            Aptr,
            Aoff,
            Adiag,
        };
        // only keep a pattern for which every index has been verified
        pattern.is_valid().then_some(pattern)
    }
}

// Numerical factorisation for a pattern recorded by a previous call to
// `_factor_inner` on a matrix with the same sparsity structure.  Performs
// the same floating point operations in the same order as `_factor_inner`
// with `logical_factor == false`.
//
// `y_vals` must be all zeros on entry and is all zeros again on return
// (also on an error return).  Row k only writes to entries of `y_vals`
// whose index is a column in the pattern of row k of L: these are the
// rows of the off-diagonal entries of column k of A, and the rows < k of
// the columns of L that are visited, all of which lie on the elimination
// tree paths that make up row k.  Each of them is reset to zero when its
// column is processed, before the row is finished.
#[allow(clippy::too_many_arguments)]
fn _refactor_numeric<T: FloatT>(
    pattern: &FactorPattern,
    Ax: &[T],
    Lx: &mut [T],
    D: &mut [T],
    Dinv: &mut [T],
    y_vals: &mut [T],
    Dsigns: &[i8],
    regularize_enable: bool,
    regularize_eps: T,
    regularize_delta: T,
    regularize_count: &mut usize,
) -> Result<usize, QDLDLError> {
    let n = pattern.n;

    // The unchecked accesses below rely on these dimensions and on the
    // index bounds established once by `FactorPattern::is_valid`.
    assert!(n > 0);
    assert!(Ax.len() == pattern.nnzA);
    assert!(Lx.len() == pattern.nnzL);
    assert!(D.len() == n && Dinv.len() == n && y_vals.len() == n && Dsigns.len() == n);
    assert!(pattern.rowptr.len() == n + 1 && pattern.Aptr.len() == n + 1);
    assert!(pattern.Adiag.len() == n);

    *regularize_count = 0;
    let mut positiveValuesInD = 0;

    debug_assert!(y_vals.iter().all(|y| y.is_zero()));

    let rows = &pattern.rows[..];
    let Li = &pattern.Li[..];
    let Aptr = &pattern.Aptr[..];
    let Aoff = &pattern.Aoff[..];
    let Adiag = &pattern.Adiag[..];
    let rowptr = &pattern.rowptr[..];

    for k in 0..n {
        // Safety: k < n, and all slices indexed with k have length n
        // (D, Dinv, Dsigns, Adiag) or n + 1 (Aptr, rowptr), as asserted
        // above.  An element of Adiag other than NO_DIAGONAL is < nnzA
        // == Ax.len().  Aptr is monotone with Aptr[n] == Aoff.len(), so
        // that i < Aoff.len().  Every entry of Aoff has pos < nnzA ==
        // Ax.len() and row < n == y_vals.len().   rowptr is monotone
        // with rowptr[n] == rows.len(), so that e < rows.len().  Every
        // row entry has col < n and first <= pos < nnzL == Lx.len() ==
        // Li.len(), so that j < Lx.len() and j < Li.len(), and every
        // element of Li is < n == y_vals.len().
        unsafe {
            // D[k] is accumulated locally and stored once.  It starts from
            // the diagonal entry of column k of A, or from zero if there
            // is no such entry.
            let diag_pos = *Adiag.get_unchecked(k);
            let mut Dk = if diag_pos == NO_DIAGONAL {
                T::zero()
            } else {
                *Ax.get_unchecked(diag_pos as usize)
            };

            // scatter the off-diagonal part of column k of A
            let a_first = *Aptr.get_unchecked(k) as usize;
            let a_last = *Aptr.get_unchecked(k + 1) as usize;
            for i in a_first..a_last {
                let a = *Aoff.get_unchecked(i);
                *y_vals.get_unchecked_mut(a.row as usize) = *Ax.get_unchecked(a.pos as usize);
            }

            // eliminate along row k of L
            let r_first = *rowptr.get_unchecked(k) as usize;
            let r_last = *rowptr.get_unchecked(k + 1) as usize;
            for e in r_first..r_last {
                let entry = *rows.get_unchecked(e);
                let cidx = entry.col as usize;
                let pos = entry.pos as usize;
                let y_vals_cidx = *y_vals.get_unchecked(cidx);

                for j in (entry.first as usize)..pos {
                    let Lij = *Li.get_unchecked(j) as usize;
                    *y_vals.get_unchecked_mut(Lij) -= *Lx.get_unchecked(j) * y_vals_cidx;
                }

                // Now I have the cidx^th element of y = L\b.
                // so compute the corresponding element of
                // this row of L and put it into the right place
                let Lx_pos = y_vals_cidx * *Dinv.get_unchecked(cidx);
                *Lx.get_unchecked_mut(pos) = Lx_pos;
                Dk -= y_vals_cidx * Lx_pos;

                // reset the y_vals back to zero once I'm done with it
                *y_vals.get_unchecked_mut(cidx) = T::zero();
            }

            // apply dynamic regularization
            if regularize_enable {
                let sign = T::from_i8(*Dsigns.get_unchecked(k)).unwrap();
                if Dk * sign < regularize_eps {
                    Dk = regularize_delta * sign;
                    *regularize_count += 1;
                }
            }
            *D.get_unchecked_mut(k) = Dk;

            // Maintain a count of the positive entries
            // in D.  If we hit a zero, we can't factor
            // this matrix, so abort
            if Dk.is_zero() {
                // `_factor_inner` clears all of D up front, so the
                // entries that have not been reached are zero there
                D[k + 1..].fill(T::zero());
                return Err(QDLDLError::ZeroPivot);
            }
            if Dk > T::zero() {
                positiveValuesInD += 1;
            }

            // compute the inverse of the diagonal
            *Dinv.get_unchecked_mut(k) = T::recip(Dk);
        }
    }

    Ok(positiveValuesInD)
}

const QDLDL_UNKNOWN: usize = usize::MAX;
const QDLDL_USED: bool = true;
const QDLDL_UNUSED: bool = false;

// Compute the elimination tree for a quasidefinite matrix
// in compressed sparse column form.

fn _etree(
    n: usize,
    Ap: &[usize],
    Ai: &[usize],
    work: &mut [usize],
    Lnz: &mut [usize],
    etree: &mut [usize],
) -> Result<usize, QDLDLError> {
    // zero out Lnz and work.  Set all etree values to unknown
    work.fill(0);
    Lnz.fill(0);
    etree.fill(QDLDL_UNKNOWN);

    // compute the elimination tree
    for j in 0..n {
        work[j] = j;
        for istart in Ai.iter().take(Ap[j + 1]).skip(Ap[j]) {
            let mut i = *istart;

            while work[i] != j {
                if etree[i] == QDLDL_UNKNOWN {
                    etree[i] = j;
                }
                Lnz[i] += 1; // nonzeros in this column
                work[i] = j;
                i = etree[i];
            }
        }
    }

    Ok(0)
}

//allow too_many_arguments since this follows the implementation
//of the C version of QDLDL.
#[allow(clippy::too_many_arguments)]
fn _factor_inner<T: FloatT>(
    n: usize,
    Ap: &[usize],
    Ai: &[usize],
    Ax: &[T],
    Lp: &mut [usize],
    Li: &mut [usize],
    Lx: &mut [T],
    D: &mut [T],
    Dinv: &mut [T],
    Lnz: &[usize],
    etree: &[usize],
    bwork: &mut [bool],
    iwork: &mut [usize],
    fwork: &mut [T],
    logical_factor: bool,
    Dsigns: &[i8],
    regularize_enable: bool,
    regularize_eps: T,
    regularize_delta: T,
    regularize_count: &mut usize,
    mut recorder: Option<&mut PatternRecorder>,
) -> Result<usize, QDLDLError> {
    *regularize_count = 0;
    let mut positiveValuesInD = 0;

    // partition working memory into pieces
    let y_markers = bwork;
    let (y_idx, iwork) = iwork.split_at_mut(n);
    let (elim_buffer, next_colspace) = iwork.split_at_mut(n);
    let y_vals = fwork;

    //set Lp to cumsum(Lnz), starting from zero
    Lp[0] = 0;
    let mut acc = 0;
    for (Lp, Lnz) in zip(&mut Lp[1..], Lnz) {
        acc += Lnz;
        *Lp = acc;
    }

    //  set all y_idx to be 'unused' initially
    // in each column of L, the next available space
    // to start is just the first space in the column
    y_markers.fill(QDLDL_UNUSED);
    y_vals.fill(T::zero());
    D.fill(T::zero());
    next_colspace.copy_from_slice(&Lp[0..Lp.len() - 1]);

    if !logical_factor {
        // First element of the diagonal D.
        D[0] = Ax[0];
        if regularize_enable {
            let sign = T::from_i8(Dsigns[0]).unwrap();
            if D[0] * sign < regularize_eps {
                D[0] = regularize_delta * sign;
                *regularize_count += 1;
            }
        }

        if D[0].is_zero() {
            return Err(QDLDLError::ZeroPivot);
        }
        if D[0] > T::zero() {
            positiveValuesInD += 1;
        }
        Dinv[0] = T::recip(D[0]);
    }

    // Start from second row (k=1) here. The upper LH corner is trivially 0
    // in L b/c we are only computing the subdiagonal elements
    for k in 1..n {
        // NB : For each k, we compute a solution to
        // y = L(0:(k-1),0:k-1))\b, where b is the kth
        // column of A that sits above the diagonal.
        // The solution y is then the kth row of L,
        // with an implied '1' at the diagonal entry.

        // number of nonzeros in this row of L
        let mut nnz_y = 0; // number of elements in this row

        // This loop determines where nonzeros
        // will go in the kth row of L, but doesn't
        // compute the actual values

        for i in Ap[k]..Ap[k + 1] {
            let bidx = Ai[i]; //we are working on this element of b

            // Initialize D[k] as the element of this column
            // corresponding to the diagonal place.  Don't use
            // this element as part of the elimination step
            // that computes the k^th row of L
            if bidx == k {
                D[k] = Ax[i];
                continue;
            }

            y_vals[bidx] = Ax[i]; // initialise y(bidx) = b(bidx)

            // use the forward elimination tree to figure
            // out which elements must be eliminated after
            // this element of b
            let next_idx = bidx;

            if y_markers[next_idx] == QDLDL_UNUSED {
                //this y term not already visited

                y_markers[next_idx] = QDLDL_USED; //I touched this one
                elim_buffer[0] = next_idx; // It goes at the start of the current list
                let mut nnz_e = 1; //length of unvisited elimination path from here

                let mut next_idx = etree[bidx];

                while next_idx != QDLDL_UNKNOWN && next_idx < k {
                    if y_markers[next_idx] == QDLDL_USED {
                        break;
                    }

                    y_markers[next_idx] = QDLDL_USED; // I touched this one
                    elim_buffer[nnz_e] = next_idx; // It goes in the current list
                    next_idx = etree[next_idx]; // one step further along tree
                    nnz_e += 1; // the list is one longer than before
                }

                // now put the buffered elimination list into
                // my current ordering in reverse order
                while nnz_e != 0 {
                    nnz_e -= 1;
                    y_idx[nnz_y] = elim_buffer[nnz_e];
                    nnz_y += 1;
                }
            }
        }

        // This for loop places nonzeros values in the k^th row
        for i in (0..nnz_y).rev() {
            // which column are we working on?
            let cidx = y_idx[i];

            // loop along the elements in this
            // column of L and subtract to solve to y
            let tmp_idx = next_colspace[cidx];

            // don't compute Lx for logical factorisation
            // this logic is not implemented in the C version
            if !logical_factor {
                let y_vals_cidx = y_vals[cidx];

                let (f, l) = (Lp[cidx], tmp_idx);
                unsafe {
                    //Safety : Here the Lij index comes from the rowval
                    //field of the sparse L factor matrix, and should
                    //always be bounded by the matrix dimension.
                    for (&Lxj, &Lij) in zip(&Lx[f..l], &Li[f..l]) {
                        *(y_vals.get_unchecked_mut(Lij)) -= Lxj * y_vals_cidx;
                    }

                    // Now I have the cidx^th element of y = L\b.
                    // so compute the corresponding element of
                    // this row of L and put it into the right place
                    let Lx_tmp_idx = y_vals_cidx * *Dinv.get_unchecked(cidx);
                    *Lx.get_unchecked_mut(tmp_idx) = Lx_tmp_idx;
                    *D.get_unchecked_mut(k) -= y_vals_cidx * Lx_tmp_idx;
                }
            }

            // record which row it went into
            Li[tmp_idx] = k;
            next_colspace[cidx] += 1;
            if let Some(recorder) = recorder.as_deref_mut() {
                recorder.push(cidx, Lp[cidx], tmp_idx);
            }

            // reset the y_vals and indices back to zero and QDLDL_UNUSED
            // once I'm done with them
            y_vals[cidx] = T::zero();
            y_markers[cidx] = QDLDL_UNUSED;
        }

        if !logical_factor {
            // apply dynamic regularization
            if regularize_enable {
                let sign = T::from_i8(Dsigns[k]).unwrap();
                if D[k] * sign < regularize_eps {
                    D[k] = regularize_delta * sign;
                    *regularize_count += 1;
                }
            }

            // Maintain a count of the positive entries
            // in D.  If we hit a zero, we can't factor
            // this matrix, so abort
            if D[k].is_zero() {
                return Err(QDLDLError::ZeroPivot);
            }
            if D[k] > T::zero() {
                positiveValuesInD += 1;
            }

            // compute the inverse of the diagonal
            Dinv[k] = T::recip(D[k]);
        }

        if let Some(recorder) = recorder.as_deref_mut() {
            recorder.end_row();
        }
    } //end for k

    Ok(positiveValuesInD)
}

// Solves (L+I)x = b, with x replacing b (with standard bounds checks)
fn _lsolve_safe<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], x: &mut [T]) {
    for i in 0..x.len() {
        let xi = x[i];
        let (f, l) = (Lp[i], Lp[i + 1]);
        let Lx = &Lx[f..l];
        let Li = &Li[f..l];
        for (&Lij, &Lxj) in zip(Li, Lx) {
            x[Lij] -= Lxj * xi;
        }
    }
}

// Solves (L+I)'x = b, with x replacing b (with standard bounds checks)
fn _ltsolve_safe<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], x: &mut [T]) {
    for i in (0..x.len()).rev() {
        let mut s = T::zero();
        let (f, l) = (Lp[i], Lp[i + 1]);
        let Lx = &Lx[f..l];
        let Li = &Li[f..l];
        for (&Lij, &Lxj) in zip(Li, Lx) {
            s += Lxj * x[Lij];
        }
        x[i] -= s;
    }
}

// -------------------------------------
// Versions of L\x and Lᵀ \ x that use unchecked indexing.
//
// Safety : The values in colptr array Lp at the time this
// function is reached should be bounded by the sizes of the
// arrays in Lx and Li.  The length of x should be compatible
// with the row index entries in Li
// -------------------------------------

// Solves (L+I)x = b, with x replacing b.  Unchecked version
fn _lsolve_unsafe<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], x: &mut [T]) {
    unsafe {
        for i in 0..x.len() {
            let xi = *x.get_unchecked(i);
            let f = *Lp.get_unchecked(i);
            let l = *Lp.get_unchecked(i + 1);
            for (&Lxj, &Lij) in zip(&Lx[f..l], &Li[f..l]) {
                *(x.get_unchecked_mut(Lij)) -= Lxj * xi;
            }
        }
    }
}

// Solves (L+I)'x = b, with x replacing b.  Unchecked version.
fn _ltsolve_unsafe<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], x: &mut [T]) {
    unsafe {
        for i in (0..x.len()).rev() {
            let mut s = T::zero();
            let f = *Lp.get_unchecked(i);
            let l = *Lp.get_unchecked(i + 1);
            for (&Lxj, &Lij) in zip(&Lx[f..l], &Li[f..l]) {
                s += Lxj * (*x.get_unchecked(Lij));
            }
            *x.get_unchecked_mut(i) -= s;
        }
    }
}

// Solves D(L+I)'x = b, with x replacing b.  Unchecked version.
fn _dltsolve_unsafe<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], Dinv: &[T], x: &mut [T]) {
    unsafe {
        for i in (0..x.len()).rev() {
            let mut s = T::zero();
            let f = *Lp.get_unchecked(i);
            let l = *Lp.get_unchecked(i + 1);
            for (&Lxj, &Lij) in zip(&Lx[f..l], &Li[f..l]) {
                s += Lxj * (*x.get_unchecked(Lij));
            }

            let xi = x.get_unchecked_mut(i);
            *xi *= *Dinv.get_unchecked(i);
            *xi -= s;
        }
    }
}

// Solves Ax = b where A has given LDL factors, with x replacing b
fn _solve<T: FloatT>(Lp: &[usize], Li: &[usize], Lx: &[T], Dinv: &[T], b: &mut [T]) {
    // We call the `unsafe`d version of the forward and backward substitution
    // functions here, since the matrix data should be well posed and x of
    // compatible dimensions.   For super safety or debugging purposes, there
    // are also `safe` versions implemented above.
    _lsolve_unsafe(Lp, Li, Lx, b);

    // combined D and L^T solve in one pass
    _dltsolve_unsafe(Lp, Li, Lx, Dinv, b);

    // in separate passes for reference
    //zip(b.iter_mut(), Dinv).for_each(|(b, d)| *b *= *d);
    //_ltsolve_unsafe(Lp, Li, Lx, b);
}

// -------------------------------------
// Structure of the triangular solves (pattern of L plus permutation),
// held privately with 32 bit indices so that the solve kernels can
// use unchecked indexing soundly and with a smaller memory footprint.
//
// Invariants, established by `SolvePattern::new` and never changed
// afterwards (all fields are private and there are no mutating methods):
//   (1) Lp.len() == n + 1
//   (2) Lp[0] == 0, Lp is nondecreasing and Lp[n] == Li.len()
//   (3) Li[j] < n for every j
//   (4) perm.len() == n and perm[i] < n for every i
//   (5) for every column i and every j in Lp[i]..Lp[i+1], Lj[j] == i
//       and Li[j] > i (i.e. Lj is the column index of entry j, and L is
//       strictly lower triangular)
//   (6) Lj.len() == Li.len() + 1, and the final element of Lj is
//       u32::MAX, which is not a column index since n < u32::MAX
//   (7) `segments` partitions the columns 0..n into consecutive ranges,
//       i.e. the `cols` fields add up to n.   A segment with rows == 0
//       makes no further promise.  A segment with rows == K > 0 that
//       starts at column c and has R columns is a "run": K <= RUN_MAX_ROWS,
//       R >= 1, every one of its columns has exactly K entries, so that
//       Lp[c + t] == Lp[c] + K * t for t in 0..=R, and every column has
//       the row indices of the first one, Li[Lp[c] + K * t + k] ==
//       Li[Lp[c] + k], which are strictly increasing in k.  With (5),
//       these K rows are all larger than c + R - 1, so none of them is a
//       column of the run.
// -------------------------------------
#[derive(Debug)]
struct SolvePattern {
    n: usize,
    Lp: Vec<u32>,
    Li: Vec<u32>,
    Lj: Vec<u32>,
    perm: Vec<u32>,
    segments: Vec<SolveSegment>,
}

// A range of consecutive columns of L, see invariant (7) of SolvePattern
#[derive(Debug, Clone, Copy, PartialEq)]
struct SolveSegment {
    // number of entries in each column if the segment
    // is a run of columns with the same rows, otherwise 0
    rows: u32,
    // number of columns
    cols: u32,
}

// Longest column that is handled as part of a run
const RUN_MAX_ROWS: usize = 3;
// Shortest sequence of columns with the same rows that is made a run
const RUN_MIN_COLS: usize = 4;

impl SolvePattern {
    // Returns None if the structure is malformed or does not fit
    // into 32 bit indices.  Callers then use the generic solve path.
    fn new(Lp: &[usize], Li: &[usize], perm: &[usize]) -> Option<Self> {
        let n = perm.len();
        let nnz = Li.len();

        if Lp.len() != n + 1 || n >= u32::MAX as usize || nnz >= u32::MAX as usize {
            return None;
        }
        if Lp[0] != 0 || Lp[n] != nnz || !Lp.windows(2).all(|c| c[0] <= c[1]) {
            return None;
        }
        if !Li.iter().all(|&i| i < n) || !perm.iter().all(|&i| i < n) {
            return None;
        }

        // The fused inverse permutation writes in a different order than
        // the generic path, which is only equivalent for a bijection.
        let mut seen = vec![false; n];
        for &p in perm {
            if std::mem::replace(&mut seen[p], true) {
                return None;
            }
        }

        // column index of every entry, checking strict lower triangularity
        let mut Lj = Vec::with_capacity(nnz + 1);
        for i in 0..n {
            for &row in &Li[Lp[i]..Lp[i + 1]] {
                if row <= i {
                    return None;
                }
                Lj.push(i as u32);
            }
        }
        // terminator for loops that scan Lj for the end of a column
        Lj.push(u32::MAX);

        // all values are known to be < u32::MAX here
        Some(Self {
            n,
            Lp: Lp.iter().map(|&v| v as u32).collect(),
            Li: Li.iter().map(|&v| v as u32).collect(),
            Lj,
            perm: perm.iter().map(|&v| v as u32).collect(),
            segments: Self::find_segments(Lp, Li),
        })
    }

    // Splits the columns into segments as described by invariant (7).
    // Lp and Li must satisfy (1) and (2).
    fn find_segments(Lp: &[usize], Li: &[usize]) -> Vec<SolveSegment> {
        let n = Lp.len() - 1;
        let column = |i: usize| &Li[Lp[i]..Lp[i + 1]];

        let mut segments = Vec::new();
        // number of columns seen that are not yet part of a segment
        let mut pending = 0;
        let mut i = 0;
        while i < n {
            let rows = column(i);
            let mut next = i + 1;
            if (1..=RUN_MAX_ROWS).contains(&rows.len()) && rows.windows(2).all(|r| r[0] < r[1]) {
                while next < n && column(next) == rows {
                    next += 1;
                }
            }
            if next - i >= RUN_MIN_COLS {
                if pending > 0 {
                    segments.push(SolveSegment {
                        rows: 0,
                        cols: pending as u32,
                    });
                    pending = 0;
                }
                segments.push(SolveSegment {
                    rows: rows.len() as u32,
                    cols: (next - i) as u32,
                });
            } else {
                pending += next - i;
            }
            i = next;
        }
        if pending > 0 {
            segments.push(SolveSegment {
                rows: 0,
                cols: pending as u32,
            });
        }
        segments
    }

    // true if the private copy agrees with the given structure
    // (used in debug assertions only)
    fn matches(&self, Lp: &[usize], Li: &[usize], perm: &[usize]) -> bool {
        Lp.len() == self.Lp.len()
            && Li.len() == self.Li.len()
            && perm.len() == self.perm.len()
            && zip(Lp, &self.Lp).all(|(&a, &b)| a == b as usize)
            && zip(Li, &self.Li).all(|(&a, &b)| a == b as usize)
            && zip(perm, &self.perm).all(|(&a, &b)| a == b as usize)
    }

    // x[i] = b[perm[i]]
    #[inline]
    fn permute<T: Copy>(&self, x: &mut [T], b: &[T]) {
        assert_eq!(x.len(), self.n);
        assert_eq!(b.len(), self.n);
        // Safety: perm[i] < n == b.len() by invariant (4)
        unsafe {
            zip(x, &self.perm).for_each(|(x, &p)| *x = *b.get_unchecked(p as usize));
        }
    }

    // Solves (L+I)x = b, with x replacing b.   Same operations in
    // the same order as `_lsolve_safe`.
    //
    // Outside of runs this is a single loop over the entries of L in
    // storage order.   `_lsolve_safe` reads x[i] once before processing
    // column i, whereas this loop reads it once per entry.  The values read
    // are the same, because column i only writes to x[Li[j]] with Li[j] > i
    // by invariant (5).
    //
    // The columns of a run all update the same few elements of x.  Those
    // are held in registers for the duration of the run, which avoids a
    // dependency through memory from each column to the next.   Each of
    // them still receives the updates of the columns one by one in column
    // order, and no column of the run reads or writes them, see (7).
    #[inline]
    fn lsolve<T: FloatT>(&self, Lx: &[T], x: &mut [T]) {
        assert_eq!(x.len(), self.n);
        assert_eq!(Lx.len(), self.Li.len());

        let Lp = self.Lp.as_ptr();
        let Li = self.Li.as_ptr();
        let Lj = self.Lj.as_ptr();
        let Lx = Lx.as_ptr();
        let x = x.as_mut_ptr();

        // Safety: by (7) the segments partition the columns, so that
        // first + cols <= n at every step and the reads of Lp are in
        // bounds by (1).  For a run, (7) is the safety requirement of
        // `lsolve_run`.  Otherwise j ranges over entries of L by (2), with
        // Li[j] < n == x.len() by (3) and Lj[j] < Li[j] by (5).  All accesses
        // to x go through the one raw pointer derived from the exclusive
        // borrow.
        unsafe {
            let mut first = 0;
            for segment in &self.segments {
                let cols = segment.cols as usize;
                match segment.rows {
                    1 => self.lsolve_run::<T, 1>(Lx, x, first, cols),
                    2 => self.lsolve_run::<T, 2>(Lx, x, first, cols),
                    3 => self.lsolve_run::<T, 3>(Lx, x, first, cols),
                    _ => {
                        let begin = *Lp.add(first) as usize;
                        let end = *Lp.add(first + cols) as usize;
                        for j in begin..end {
                            let xr = x.add(*Li.add(j) as usize);
                            *xr -= *Lx.add(j) * *x.add(*Lj.add(j) as usize);
                        }
                    }
                }
                first += cols;
            }
        }
    }

    // The part of `lsolve` for a run of `cols` columns with K entries each,
    // starting at column `first`.
    //
    // Safety: the columns must be a run as described by invariant (7),
    // Lx must point to as many values as L has entries and x to n values.
    #[inline(always)]
    unsafe fn lsolve_run<T: FloatT, const K: usize>(
        &self,
        Lx: *const T,
        x: *mut T,
        first: usize,
        cols: usize,
    ) {
        const { assert!(K >= 1 && K <= RUN_MAX_ROWS) };

        // Safety: by (7) the run has K * cols entries starting at
        // Lp[first], and first + cols <= n.  Li[..] < n by (3).
        unsafe {
            let begin = *self.Lp.as_ptr().add(first) as usize;
            let rows = self.Li.as_ptr().add(begin);
            let Lx = Lx.add(begin);

            let mut acc = [T::zero(); K];
            for k in 0..K {
                acc[k] = *x.add(*rows.add(k) as usize);
            }
            for t in 0..cols {
                let xc = *x.add(first + t);
                for k in 0..K {
                    acc[k] -= *Lx.add(K * t + k) * xc;
                }
            }
            for k in 0..K {
                *x.add(*rows.add(k) as usize) = acc[k];
            }
        }
    }

    // Solves D(L+I)'y = x, with y replacing x.  Same operations in the
    // same order as `_dltsolve_unsafe`.
    #[inline]
    fn dltsolve<T: FloatT>(&self, Lx: &[T], Dinv: &[T], x: &mut [T]) {
        // Safety: the closure does not access memory
        unsafe { self.dltsolve_with(Lx, Dinv, x, |_, _| {}) }
    }

    // Solves D(L+I)'y = x, with y replacing x, and additionally scatters
    // the solution to out[perm[i]] = y[i].
    #[inline]
    fn dltsolve_ipermute<T: FloatT>(&self, Lx: &[T], Dinv: &[T], x: &mut [T], out: &mut [T]) {
        assert_eq!(out.len(), self.n);
        let perm = self.perm.as_ptr();
        let out = out.as_mut_ptr();

        // Safety: the closure is called with i < n only, so the read of
        // perm[i] is in bounds, and perm[i] < n == out.len() by (4).   out
        // is a distinct exclusive borrow, so it does not overlap x.
        unsafe {
            self.dltsolve_with(Lx, Dinv, x, |i, xi| {
                *out.add(*perm.add(i) as usize) = xi;
            })
        }
    }

    // Common kernel for the functions above.  Calls emit(i, y[i]) for every
    // i < n (in decreasing order) once y[i] has been computed.  Each y[i]
    // is final at that point, since only entries with larger index are read
    // afterwards.
    //
    // Many columns have their first entry in the row right below the
    // diagonal, so that y[i] depends on y[i+1], which was computed
    // immediately before.  In that case the value is taken from `prev`,
    // which always holds y[i+1], rather than read back from x.  It is the
    // same value, without the wait for the store to x that precedes it.
    //
    // Safety: `emit` must be safe to call for every i < n.
    #[inline(always)]
    unsafe fn dltsolve_with<T: FloatT>(
        &self,
        Lx: &[T],
        Dinv: &[T],
        x: &mut [T],
        mut emit: impl FnMut(usize, T),
    ) {
        let n = self.n;
        assert_eq!(x.len(), n);
        assert_eq!(Dinv.len(), n);
        assert_eq!(Lx.len(), self.Li.len());
        debug_assert_eq!(self.Lj.len(), self.Li.len() + 1);

        let Lp = self.Lp.as_ptr();
        let Li = self.Li.as_ptr();
        let Lj = self.Lj.as_ptr();
        let Lx = Lx.as_ptr();
        let Dinv = Dinv.as_ptr();
        let x = x.as_mut_ptr();

        // Safety: by (7) the segments partition the columns, so that
        // first <= i < last <= n throughout and reads of Lp[i], Lp[last],
        // Dinv[i] and x[i] are in bounds by (1) and the length assertions.
        // For a run, (7) is the safety requirement of `dltsolve_run`.
        //
        // Otherwise, at the top of each pass l == Lp[i+1], so f <= l <= nnz
        // by (2).  The first three entries of a column are handled without
        // a loop (most columns of a sparse factor are that short): each of
        // f, f+1, f+2 is only used after it has been found to differ from
        // l, i.e. to be < l.  The loop for the rest starts at j = f + 3 <= l
        // and advances while Lj[j] == i.  By (5) and (6) that holds exactly
        // for the j < l, and the read of Lj[j] that ends the loop is at j ==
        // l <= nnz < Lj.len().   Every j used to index Li and Lx is therefore
        // < l <= nnz == Li.len() == Lx.len(), and Li[j] < n == x.len() by (3).
        unsafe {
            let mut last = n;
            // y[last], once a column has been processed.  Not used
            // before, since no row index is equal to n.
            let mut prev = T::zero();
            for segment in self.segments.iter().rev() {
                let cols = segment.cols as usize;
                let first = last - cols;
                match segment.rows {
                    1 => {
                        prev = self.dltsolve_run::<T, 1>(Lx, Dinv, x, first, cols, prev, &mut emit)
                    }
                    2 => {
                        prev = self.dltsolve_run::<T, 2>(Lx, Dinv, x, first, cols, prev, &mut emit)
                    }
                    3 => {
                        prev = self.dltsolve_run::<T, 3>(Lx, Dinv, x, first, cols, prev, &mut emit)
                    }
                    _ => {
                        let mut l = *Lp.add(last) as usize;
                        for i in (first..last).rev() {
                            let f = *Lp.add(i) as usize;
                            let mut s = T::zero();
                            if f != l {
                                let row = *Li.add(f) as usize;
                                let xr = if row == i + 1 { prev } else { *x.add(row) };
                                s += *Lx.add(f) * xr;
                                if f + 1 != l {
                                    s += *Lx.add(f + 1) * *x.add(*Li.add(f + 1) as usize);
                                    if f + 2 != l {
                                        s += *Lx.add(f + 2) * *x.add(*Li.add(f + 2) as usize);
                                        let mut j = f + 3;
                                        while *Lj.add(j) == i as u32 {
                                            s += *Lx.add(j) * *x.add(*Li.add(j) as usize);
                                            j += 1;
                                        }
                                    }
                                }
                            }
                            l = f;

                            let mut xi = *x.add(i);
                            xi *= *Dinv.add(i);
                            xi -= s;
                            *x.add(i) = xi;
                            emit(i, xi);
                            prev = xi;
                        }
                    }
                }
                last = first;
            }
        }
    }

    // The part of `dltsolve_with` for a run of `cols` columns with K
    // entries each, starting at column `first`.   Every column of the run
    // reads the same K elements of x, which no column of the run writes
    // by (7), so they are loaded once.   `prev` must be y[first + cols] if
    // that column exists.  Returns y[first].
    //
    // Safety: the columns must be a run as described by invariant (7),
    // Lx must point to as many values as L has entries, Dinv and x to n
    // values each, and `emit` must be safe to call for every i < n.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dltsolve_run<T: FloatT, const K: usize>(
        &self,
        Lx: *const T,
        Dinv: *const T,
        x: *mut T,
        first: usize,
        cols: usize,
        mut prev: T,
        emit: &mut impl FnMut(usize, T),
    ) -> T {
        const { assert!(K >= 1 && K <= RUN_MAX_ROWS) };

        // Safety: by (7) the run has K * cols entries starting at
        // Lp[first], and first + cols <= n.  Li[..] < n by (3).
        unsafe {
            let begin = *self.Lp.as_ptr().add(first) as usize;
            let rows = self.Li.as_ptr().add(begin);
            let Lx = Lx.add(begin);

            let mut xr = [T::zero(); K];
            for k in 0..K {
                xr[k] = *x.add(*rows.add(k) as usize);
            }
            if *rows as usize == first + cols {
                xr[0] = prev;
            }
            for t in (0..cols).rev() {
                let i = first + t;
                let mut s = T::zero();
                for k in 0..K {
                    s += *Lx.add(K * t + k) * xr[k];
                }

                let mut xi = *x.add(i);
                xi *= *Dinv.add(i);
                xi -= s;
                *x.add(i) = xi;
                emit(i, xi);
                prev = xi;
            }
        }
        prev
    }
}

// Construct an inverse permutation from a permutation
fn _invperm(p: &[usize]) -> Result<Vec<usize>, QDLDLError> {
    let mut b = vec![0; p.len()];

    for (i, j) in p.iter().enumerate() {
        if *j < p.len() && b[*j] == 0 {
            b[*j] = i;
        } else {
            return Err(QDLDLError::InvalidPermutation);
        }
    }
    Ok(b)
}

// permutation and inverse permutation
// functions that require no allocation
// p must be a valid permutation vector
// in both cases for safety

pub(crate) fn permute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    debug_assert!(p.is_empty() || *p.iter().max().unwrap() < x.len());
    unsafe {
        zip(p, x).for_each(|(p, x)| *x = *b.get_unchecked(*p));
    }
}

pub(crate) fn ipermute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    debug_assert!(p.is_empty() || *p.iter().max().unwrap() < x.len());
    unsafe {
        zip(p, b).for_each(|(p, b)| *x.get_unchecked_mut(*p) = *b);
    }
}

// Given a sparse symmetric matrix `A` (with only upper triangular entries), return
// permuted sparse symmetric matrix `P` (also only upper triangular) given the
// inverse permutation vector `iperm`."
pub(crate) fn permute_symmetric<T: FloatT>(
    A: &CscMatrix<T>,
    iperm: &[usize],
) -> (CscMatrix<T>, Vec<usize>) {
    // perform a number of argument checks
    let (_m, n) = A.size();
    let mut P = CscMatrix::<T>::spalloc((n, n), A.nnz());

    // we will record a mapping of entries from A to PAPt
    let mut AtoPAPt = vec![0; A.nnz()];

    _permute_symmetric_inner(
        A,
        &mut AtoPAPt,
        iperm,
        &mut P.rowval,
        &mut P.colptr,
        &mut P.nzval,
    );
    (P, AtoPAPt)
}

// the main function without extra argument checks
// following the book: Timothy Davis - Direct Methods for Sparse Linear Systems

fn _permute_symmetric_inner<T: FloatT>(
    A: &CscMatrix<T>,
    AtoPAPt: &mut [usize],
    iperm: &[usize],
    Pr: &mut [usize],
    Pc: &mut [usize],
    Pv: &mut [T],
) {
    // 1. count number of entries that each column of P will have
    let n = A.nrows();
    let mut num_entries = vec![0; n];
    let Ar = &A.rowval;
    let Ac = &A.colptr;
    let Av = &A.nzval;

    // count the number of upper-triangle entries in columns of P,
    // keeping in mind the row permutation
    for colA in 0..n {
        let colP = iperm[colA];
        // loop over entries of A in column A...
        for rowA in Ar.iter().take(Ac[colA + 1]).skip(Ac[colA]) {
            let rowP = iperm[*rowA];
            // ...and check if entry is upper triangular
            if *rowA <= colA {
                // determine to which column the entry belongs after permutation
                let col_idx = max(rowP, colP);
                num_entries[col_idx] += 1;
            }
        }
    }

    // 2. calculate permuted Pc = P.colptr from number of entries
    // Pc is one longer than num_entries here.
    Pc[0] = 0;
    let mut acc = 0;
    for (Pckp1, ne) in zip(&mut Pc[1..], &num_entries) {
        *Pckp1 = acc + ne;
        acc = *Pckp1;
    }
    // reuse this memory to keep track of free entries in rowval
    num_entries.copy_from_slice(&Pc[0..n]);

    // use alias
    let mut row_starts = num_entries;

    // 3. permute the row entries and position of corresponding nzval
    for colA in 0..n {
        let colP = iperm[colA];
        // loop over rows of A and determine where each row entry of A should be stored
        for rowA_idx in Ac[colA]..Ac[colA + 1] {
            let rowA = Ar[rowA_idx];
            // check if upper triangular
            if rowA <= colA {
                let rowP = iperm[rowA];
                // determine column to store the entry
                let col_idx = max(colP, rowP);

                // find next free location in rowval (this results in unordered columns in the rowval)
                let rowP_idx = row_starts[col_idx];

                // store rowval and nzval
                Pr[rowP_idx] = min(colP, rowP);
                Pv[rowP_idx] = Av[rowA_idx];

                //record this into the mapping vector
                AtoPAPt[rowA_idx] = rowP_idx;

                // increment next free location
                row_starts[col_idx] += 1;
            }
        }
    }
}

pub(crate) fn get_amd_ordering<T: FloatT>(
    A: &CscMatrix<T>,
    amd_dense_scale: f64,
) -> (Vec<usize>, Vec<usize>, amd::Info) {
    // PJG: For interested readers - setting amd_dense_scale to 1.5 seems to work better
    // for KKT systems in QP problems, but this ad hoc method can surely be improved

    // computes a permutation for A using AMD default parameters
    let mut control = amd::Control::default();
    control.dense *= amd_dense_scale; //increase the default value
    let (perm, iperm, info) = amd::order(A.nrows(), &A.colptr, &A.rowval, &control).unwrap();
    (perm, iperm, info)
}

// The inputs and the result of the most recent AMD ordering
struct AmdCacheEntry {
    n: usize,
    amd_dense_scale: u64, //bit pattern
    colptr: Vec<usize>,
    rowval: Vec<usize>,
    perm: Vec<usize>,
    iperm: Vec<usize>,
}

// Patterns with more index entries than this are not remembered
const AMD_CACHE_MAX_ENTRIES: usize = 1 << 20;

thread_local! {
    static AMD_CACHE: std::cell::RefCell<Option<AmdCacheEntry>> =
        const { std::cell::RefCell::new(None) };
}

// Same as `get_amd_ordering` without the AMD statistics, but remembers
// the most recent ordering computed on the calling thread.  The ordering
// is a deterministic function of the matrix dimension, its sparsity
// pattern and the dense scale parameter only, so it is reused if and
// only if all of these are identical to those of the previous call.
// Applications that solve a sequence of problems with the same structure
// then only pay for the ordering once.
pub(crate) fn get_amd_ordering_cached<T: FloatT>(
    A: &CscMatrix<T>,
    amd_dense_scale: f64,
) -> (Vec<usize>, Vec<usize>) {
    let n = A.nrows();
    let scale_bits = amd_dense_scale.to_bits();

    // `try_with`: during thread teardown the cache may already be gone,
    // and the ordering is then simply computed.
    let cached = AMD_CACHE.try_with(|cache| {
        cache.borrow().as_ref().and_then(|entry| {
            let is_same = entry.n == n
                && entry.amd_dense_scale == scale_bits
                && entry.colptr == A.colptr
                && entry.rowval == A.rowval;
            is_same.then(|| (entry.perm.clone(), entry.iperm.clone()))
        })
    });
    if let Ok(Some(result)) = cached {
        return result;
    }

    let (perm, iperm, _) = get_amd_ordering(A, amd_dense_scale);

    if A.colptr.len() + A.rowval.len() <= AMD_CACHE_MAX_ENTRIES {
        let entry = AmdCacheEntry {
            n,
            amd_dense_scale: scale_bits,
            colptr: A.colptr.clone(),
            rowval: A.rowval.clone(),
            perm: perm.clone(),
            iperm: iperm.clone(),
        };
        let _ = AMD_CACHE.try_with(|cache| *cache.borrow_mut() = Some(entry));
    }

    (perm, iperm)
}

//configure tests of internals
#[path = "test.rs"]
#[cfg(test)]
mod test;
