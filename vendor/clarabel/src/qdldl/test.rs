use super::*;
extern crate amd;

#[cfg(test)]
fn test_matrix_4x4() -> CscMatrix<f64> {
    // A =
    //[ 8.0  -3.0   2.0    ⋅ ]
    //[  ⋅    8.0  -1.0    ⋅ ]
    //[  ⋅     ⋅    8.0  -1.0]
    //[  ⋅     ⋅     ⋅    1.0]
    let Ap = vec![0, 1, 3, 6, 8];
    let Ai = vec![0, 0, 1, 0, 1, 2, 2, 3];
    let Ax = vec![8., -3., 8., 2., -1., 8., -1., 1.];
    CscMatrix {
        m: 4,
        n: 4,
        colptr: Ap,
        rowval: Ai,
        nzval: Ax,
    }
}

fn inf_norm_diff<T: FloatT>(a: &[T], b: &[T]) -> T {
    zip(a, b).fold(T::zero(), |acc, (x, y)| T::max(acc, T::abs(*x - *y)))
}

// tests some of the private functions of QDLDL.  Configured
// as submodule from lib.rs to expose internals.

#[test]
fn test_invperm() {
    let perm = vec![3, 0, 2, 1];
    assert!(_invperm(&perm).is_ok())
}

//test fail on bad permutation
#[test]
fn test_invperm_bad_perm1() {
    let perm = vec![3, 0, 2, 0]; //repeated index
    assert!(_invperm(&perm).is_err())
}

#[test]
fn test_invperm_bad_perm2() {
    let perm = vec![4, 0, 2, 1]; //index too big
    assert!(_invperm(&perm).is_err())
}

#[test]
fn test_permute() {
    let perm = vec![3, 0, 2, 1];
    let b = vec![1., 2., 3., 4.];
    let mut x = vec![0.; 4];
    let mut y = vec![0.; 4];

    permute(&mut x, &b, &perm);
    assert_eq!(x, vec![4., 1., 3., 2.]);

    ipermute(&mut y, &x, &perm);
    assert_eq!(y, b);
}

#[test]
fn test_solve_from_factors() {
    //L =
    //[ ⋅    ⋅     ⋅    ⋅ ]
    //[1.0   ⋅     ⋅    ⋅ ]
    //[2.0  1.0    ⋅    ⋅ ]
    //[ ⋅   7.0  -3.0   ⋅ ]

    let Lp = [0, 2, 4, 5, 5];
    let Li = [1, 2, 2, 3, 3];
    let Lx = [1., 2., 1., 7., -3.];
    let _d = [4., -1., -2., 1.];
    let dinv = [0.25, -1.0, -0.5, 1.0];
    let x = [-3., 2., 1., 4.];

    //(I+L)x = b.  Back solve on b in place.
    let mut b = [-3., -1., -3., 15.];
    _lsolve_unsafe(&Lp, &Li, &Lx, &mut b);
    assert_eq!(b, x);

    let mut b = [-3., -1., -3., 15.];
    _lsolve_safe(&Lp, &Li, &Lx, &mut b);
    assert_eq!(b, x);

    //(I+L')x = b.  Back solve on b in place.
    let mut b = [1., 31., -11., 4.];
    _ltsolve_unsafe(&Lp, &Li, &Lx, &mut b);
    assert_eq!(b, x);

    let mut b = [1., 31., -11., 4.];
    _ltsolve_safe(&Lp, &Li, &Lx, &mut b);
    assert_eq!(b, x);

    //(I+L)*D*(I+L)*x = b.  Back solve on b in place;
    let mut b = vec![4., -27., -1., -279.];
    _solve(&Lp, &Li, &Lx, &dinv, &mut b);
    assert_eq!(b, x);
}

#[test]
fn test_etree() {
    let n = 4;
    let A = test_matrix_4x4();
    let mut Lnz = vec![0; n];
    let mut iwork = vec![0; 3 * n];
    let mut etree = vec![0; n];

    let _out = _etree(
        A.nrows(),
        &A.colptr,
        &A.rowval,
        &mut iwork,
        &mut Lnz,
        &mut etree,
    )
    .unwrap();

    assert_eq!(etree, vec![1, 2, 3, QDLDL_UNKNOWN]);
}

#[test]
fn test_amd() {
    let A = test_matrix_4x4();
    let (perm, iperm, _) = get_amd_ordering(&A, 1.5);
    assert_eq!(perm, [3, 0, 1, 2]);
    assert_eq!(iperm, [1, 2, 3, 0]);
}

#[test]
fn test_permute_symmetric() {
    //no permutation at all
    let A = test_matrix_4x4();
    let iperm: Vec<usize> = vec![0, 1, 2, 3];
    let (P, AtoPAPt) = permute_symmetric(&A, &iperm);

    assert_eq!(&A.colptr, &P.colptr);
    assert_eq!(&A.rowval, &P.rowval);
    assert_eq!(&A.nzval, &P.nzval);
    let linearidx: Vec<usize> = (0..AtoPAPt.len()).collect();
    assert_eq!(&linearidx, &AtoPAPt);

    //test with a permutation.  NB: the permutation
    //implemented in QDLDL produces a result in which entries
    //are not ordering by increasing row number within
    //each column, so caution is required when comparing
    //w.r.t. other tools (i.e. Matlab/Julia/Python etc)

    let mut A = test_matrix_4x4();

    //set the problem data to increasing values columnwise
    for i in 0..A.nzval.len() {
        A.nzval[i] = i as f64 + 1.;
    }

    let perm: Vec<usize> = vec![2, 3, 0, 1];
    let iperm = _invperm(&perm).unwrap();
    let (P, _) = permute_symmetric(&A, &iperm);

    assert_eq!(&P.colptr, &vec![0, 1, 3, 5, 8]);
    assert_eq!(&P.rowval, &vec![0, 0, 1, 2, 0, 2, 3, 0]);
    assert_eq!(&P.nzval, &vec![6.0, 7.0, 8.0, 1.0, 4.0, 2.0, 3.0, 5.0]);
}

#[test]
fn test_settings_builder() {
    //NB: the default regularize_eps is 1e-12.  Use this
    //as a reference point throughout
    let expected_regularize_eps = 1e-12;

    //check that defaults appear when not using builder
    let opts = QDLDLSettings::<f64>::default();
    assert_eq!(opts.regularize_eps, expected_regularize_eps);

    //same thing through the builder
    let opts = QDLDLSettingsBuilder::<f64>::default().build().unwrap();
    assert_eq!(opts.regularize_eps, expected_regularize_eps);

    //and now a custom builder
    let opts = QDLDLSettingsBuilder::default()
        .perm(vec![0, 1, 2, 3])
        .logical(false)
        .regularize_enable(true)
        .regularize_eps(1e-3)
        .regularize_delta(1e-3)
        .build()
        .unwrap();

    assert_eq!(opts.regularize_eps, 1e-3);
    assert_eq!(opts.regularize_delta, 1e-3);
}

#[test]
fn test_solve_basic() {
    let A = test_matrix_4x4();

    //default settings but no permutation
    let opts = QDLDLSettingsBuilder::default()
        .perm(vec![0, 1, 2, 3])
        .build()
        .unwrap();

    let mut factors = QDLDLFactorisation::new(&A, Some(opts)).unwrap();
    let x = [1., -2., 3., -4.];
    let mut b = [20.0, -22.0, 32.0, -7.0];
    //solves in place
    factors.solve(&mut b);
    assert!(inf_norm_diff(&x, &b) <= 1e-8);

    //now with all defaults, including amd
    let mut factors = QDLDLFactorisation::new(&A, None).unwrap();
    let x = [1., -2., 3., -4.];
    let mut b = [20.0, -22.0, 32.0, -7.0];
    //solves in place
    factors.solve(&mut b);
    assert!(inf_norm_diff(&x, &b) <= 1e-8);

    //user specified permutation
    let opts = QDLDLSettingsBuilder::<f64>::default()
        .perm(vec![3, 0, 2, 1])
        .build()
        .unwrap();
    let mut factors = QDLDLFactorisation::new(&A, Some(opts)).unwrap();
    let x = [1., -2., 3., -4.];
    let mut b = [20.0, -22.0, 32.0, -7.0];
    //solves in place
    factors.solve(&mut b);
    assert!(inf_norm_diff(&x, &b) <= 1e-8);
}

#[test]
#[should_panic]
fn test_solve_logical() {
    let A = test_matrix_4x4();
    //logical first, then refactor and solve
    let opts = QDLDLSettingsBuilder::default()
        .logical(true)
        .build()
        .unwrap();

    let mut factors = QDLDLFactorisation::new(&A, Some(opts)).unwrap();
    let mut b = [20.0, -22.0, 32.0, -7.0];
    //solves in place
    factors.solve(&mut b); //should panic
}

#[test]
fn test_solve_logical_refactor() {
    let A = test_matrix_4x4();
    //logical first, then refactor and solve
    let opts = QDLDLSettingsBuilder::default()
        .logical(true)
        .build()
        .unwrap();

    let mut factors = QDLDLFactorisation::new(&A, Some(opts)).unwrap();
    let x = [1., -2., 3., -4.];
    let mut b = [20.0, -22.0, 32.0, -7.0];
    //solves in place
    assert!(factors.refactor().is_ok());
    factors.solve(&mut b);
    assert!(inf_norm_diff(&x, &b) <= 1e-8);
}

#[test]
fn test_bad_numeric_pivot() {
    //Disable regularization to force an exact zero pivot
    let opts = QDLDLSettingsBuilder::default()
        .regularize_enable(false)
        .build()
        .unwrap();

    //set the first element of A to zero (top left)
    let mut A = test_matrix_4x4();
    A.nzval[0] = 0.;
    assert!(QDLDLFactorisation::new(&A, Some(opts.clone())).is_err());

    //set the final element of A to zero (top left)
    let mut A = test_matrix_4x4();
    *A.nzval.last_mut().unwrap() = 0.;
    assert!(QDLDLFactorisation::new(&A, Some(opts)).is_err());
}

#[test]
fn test_lower_triangular() {
    //create a matrix with a logical zero on the diagonal
    let opts = QDLDLSettingsBuilder::default()
        .logical(true)
        .build()
        .unwrap();

    let A = CscMatrix::from(&[
        //
        [1.0, 3.0, 5.0],
        [2.0, 3.0, 6.0],
        [1.0, 4.0, 7.0],
    ]);
    assert!(QDLDLFactorisation::new(&A, Some(opts)).is_err());
}

#[test]
fn test_zero_column_error() {
    //create a matrix with a logical zero on the diagonal
    let opts = QDLDLSettingsBuilder::default()
        .logical(true)
        .build()
        .unwrap();

    let A = CscMatrix::from(&[
        //
        [1.0, 0.0, 5.0],
        [0.0, 0.0, 6.0],
        [1.0, 0.0, 7.0],
    ]);

    assert!(QDLDLFactorisation::new(&A, Some(opts)).is_err());
}

// A numerical refactorisation uses the elimination pattern recorded by the
// first factorisation.  It must reproduce a from-scratch factorisation of
// the same data bit for bit.
#[test]
fn test_refactor_matches_fresh_factorisation() {
    // deterministic pseudo random values in (0,1)
    let mut state = 0x2545F4914F6CDD1D_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    // quasidefinite test matrix with a banded part, a few long range
    // couplings and one dense column, upper triangle only
    let n = 60;
    let (mut I, mut J, mut V) = (vec![], vec![], vec![]);
    let mut Dsigns = vec![1_i8; n];
    for j in 0..n {
        if j >= n / 2 {
            Dsigns[j] = -1;
        }
        for i in 0..j {
            let coupled = j - i <= 2 || (i * 7 + j * 3) % 11 == 0 || j == n - 1;
            if coupled {
                I.push(i);
                J.push(j);
                V.push(next() - 0.5);
            }
        }
        I.push(j);
        J.push(j);
        V.push(Dsigns[j] as f64 * (40.0 + next()));
    }
    let mut A = CscMatrix::new_from_triplets(n, n, I, J, V);
    let indices: Vec<usize> = (0..A.nnz()).collect();

    let opts = QDLDLSettingsBuilder::default()
        .logical(true)
        .Dsigns(Dsigns.clone())
        .build()
        .unwrap();
    let mut factors = QDLDLFactorisation::<f64>::new(&A, Some(opts)).unwrap();
    assert!(factors.workspace.pattern.is_some());

    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();

    for _ in 0..3 {
        // new values, same signs on the diagonal
        for v in A.nzval.iter_mut() {
            *v = next() - 0.5;
        }
        for j in 0..n {
            let diag = A.colptr[j + 1] - 1;
            assert_eq!(A.rowval[diag], j);
            A.nzval[diag] = Dsigns[j] as f64 * (40.0 + next());
        }

        factors.update_values(&indices, &A.nzval);
        factors.refactor().unwrap();

        let opts = QDLDLSettingsBuilder::default()
            .perm(factors.perm.clone())
            .Dsigns(Dsigns.clone())
            .build()
            .unwrap();
        let fresh = QDLDLFactorisation::<f64>::new(&A, Some(opts)).unwrap();

        assert_eq!(factors.L.colptr, fresh.L.colptr);
        assert_eq!(factors.L.rowval, fresh.L.rowval);
        assert_eq!(bits(&factors.L.nzval), bits(&fresh.L.nzval));
        assert_eq!(bits(&factors.D), bits(&fresh.D));
        assert_eq!(bits(&factors.Dinv), bits(&fresh.Dinv));
        assert_eq!(factors.positive_inertia(), fresh.positive_inertia());
        assert_eq!(factors.regularize_count(), fresh.regularize_count());

        // the mapped update path writes the same data
        let mapped = factors.map_indices(&indices);
        let scrambled: Vec<f64> = A.nzval.iter().map(|v| v + 1.0).collect();
        factors.update_values(&indices, &scrambled);
        factors.update_values_mapped(&mapped, &A.nzval);
        factors.refactor().unwrap();
        assert_eq!(bits(&factors.L.nzval), bits(&fresh.L.nzval));
        assert_eq!(bits(&factors.D), bits(&fresh.D));
    }
}

// a zero pivot found by the numerical refactorisation is reported, and
// the factorisation remains usable afterwards
#[test]
fn test_refactor_zero_pivot() {
    let A = test_matrix_4x4();
    let indices: Vec<usize> = (0..A.nnz()).collect();
    let opts = QDLDLSettingsBuilder::default()
        .perm(vec![0, 1, 2, 3])
        .regularize_enable(false)
        .build()
        .unwrap();
    let mut factors = QDLDLFactorisation::<f64>::new(&A, Some(opts)).unwrap();
    assert!(factors.workspace.pattern.is_some());
    let D = factors.D.clone();

    let mut vals = A.nzval.clone();
    vals[1] = 0.0; // A[0,1]
    vals[2] = 0.0; // A[1,1]
    factors.update_values(&indices, &vals);
    assert!(matches!(factors.refactor(), Err(QDLDLError::ZeroPivot)));
    assert_eq!(factors.D[2..], [0.0, 0.0]);

    factors.update_values(&indices, &A.nzval);
    factors.refactor().unwrap();
    assert_eq!(factors.D, D);
}

// The segmented triangular solves must reproduce the generic kernels
// bit for bit, on a structure that mixes runs of all supported widths
// with ordinary columns, chained and unchained.
#[test]
fn test_solve_pattern_segments_bitwise() {
    // column -> row indices (strictly lower triangular)
    let mut cols: Vec<Vec<usize>> = Vec::new();
    let n = 60;
    for i in 0..n {
        let rows: Vec<usize> = match i {
            // runs with one, two and three rows; the second one
            // is followed directly by its first row
            0..=5 => vec![40],
            6..=12 => vec![13, 50],
            13 => vec![14, 20, 21, 22, 59],
            14..=19 => vec![20, 21, 22],
            // too short to be a run
            20..=22 => vec![23, 30],
            // rows not strictly increasing: never a run
            23..=28 => vec![31, 30],
            29 => vec![],
            // long columns
            30..=35 => (i + 1..n).step_by(3).collect(),
            36..=45 => vec![46, 47, 58],
            _ => (i + 1..n).filter(|r| (r + i) % 4 != 1).collect(),
        };
        cols.push(rows);
    }
    let mut Lp = vec![0usize];
    let mut Li = Vec::new();
    for rows in &cols {
        Li.extend_from_slice(rows);
        Lp.push(Li.len());
    }
    let perm: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
    let pattern = SolvePattern::new(&Lp, &Li, &perm).unwrap();

    let total: usize = pattern.segments.iter().map(|s| s.cols as usize).sum();
    assert_eq!(total, n);
    for k in 1..=3 {
        assert!(pattern.segments.iter().any(|s| s.rows == k));
    }
    assert!(pattern.segments.iter().any(|s| s.rows == 0));

    // deterministic values of mixed sign and magnitude
    let mut state = 0x2545f4914f6cdd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
    };
    let Lx: Vec<f64> = (0..Li.len()).map(|_| next()).collect();
    let Dinv: Vec<f64> = (0..n).map(|_| next() + 2.5).collect();
    let b: Vec<f64> = (0..n).map(|_| next()).collect();

    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let mut x_ref = b.clone();
    _lsolve_safe(&Lp, &Li, &Lx, &mut x_ref);
    let mut x = b.clone();
    pattern.lsolve(&Lx, &mut x);
    assert_eq!(bits(&x), bits(&x_ref));

    _dltsolve_unsafe(&Lp, &Li, &Lx, &Dinv, &mut x_ref);
    let mut y = x.clone();
    pattern.dltsolve(&Lx, &Dinv, &mut y);
    assert_eq!(bits(&y), bits(&x_ref));

    let mut out = vec![0.0; n];
    pattern.dltsolve_ipermute(&Lx, &Dinv, &mut x, &mut out);
    assert_eq!(bits(&x), bits(&x_ref));
    let mut out_ref = vec![0.0; n];
    ipermute(&mut out_ref, &x_ref, &perm);
    assert_eq!(bits(&out), bits(&out_ref));
}
