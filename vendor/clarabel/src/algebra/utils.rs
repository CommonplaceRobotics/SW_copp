//! Internal utility functions and helpers.

// assorted other functionality missing from std

// a drop-in replacement for the julia "findall" function,
// which serves as a vectorized version of the std::iter::position
// returning indices of *all* elements satisfying a predicate

use crate::qdldl;
use num_traits::Num;
use std::cmp::Ordering;

#[cfg_attr(not(feature = "sdp"), allow(dead_code))]
pub(crate) trait PositionAll<T>: Iterator<Item = T> {
    fn position_all<F>(&mut self, predicate: F) -> Vec<usize>
    where
        F: FnMut(&T) -> bool;
}

impl<T, I> PositionAll<T> for I
where
    I: Iterator<Item = T>,
{
    fn position_all<F>(&mut self, mut f: F) -> Vec<usize>
    where
        F: FnMut(&T) -> bool,
    {
        self.enumerate()
            .filter(|(_, item)| f(item))
            .map(|(index, _)| index)
            .collect::<Vec<_>>()
    }
}

// permutation and inverse permutation
pub(crate) fn permute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    qdldl::permute(x, b, p);
}

#[allow(dead_code)]
pub(crate) fn ipermute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    qdldl::ipermute(x, b, p);
}

// Construct an inverse permutation from a permutation
#[cfg_attr(not(feature = "sdp"), allow(dead_code))]
pub(crate) fn invperm(p: &[usize]) -> Vec<usize> {
    let mut b = vec![0; p.len()];
    for (i, j) in p.iter().enumerate() {
        assert!(*j < p.len() && b[*j] == 0);
        b[*j] = i;
    }
    b
}

#[allow(dead_code)]
pub(crate) fn sortperm<T>(p: &mut [usize], v: &[T])
where
    T: Sized + Ord + Copy,
{
    assert_eq!(p.len(), v.len());
    p.iter_mut().enumerate().for_each(|(i, p)| *p = i);
    p.sort_by_key(|&k| v[k]);
}

#[cfg_attr(not(feature = "sdp"), allow(dead_code))]
pub(crate) fn sortperm_rev<T>(p: &mut [usize], v: &[T])
where
    T: Sized + Ord + Copy,
{
    assert_eq!(p.len(), v.len());
    sortperm_by(p, v, |&a, &b| b.cmp(&a));
}

pub(crate) fn sortperm_by<T, F>(p: &mut [usize], v: &[T], compare: F)
where
    F: FnMut(&T, &T) -> Ordering,
{
    assert_eq!(p.len(), v.len());
    p.iter_mut().enumerate().for_each(|(i, p)| *p = i);
    let mut f = compare;
    p.sort_by(|&i, &j| f(&v[i], &v[j]));
}

// Computes the permutation `p` that sorts the triplet indices (I,J) by
// column J, then by row I, with ties left in their original order.  This
// is the unique result of a stable sort with that ordering, so it is the
// same permutation that `sortperm_by` produces with the comparison
// `J[a].cmp(&J[b]).then(I[a].cmp(&I[b]))`.
//
// Uses two stable counting sort passes (by row, then by column) instead
// of a comparison sort.  `work` is scratch space with the same length as
// `p`.  Returns false without a usable result in `p` if the method is not
// applicable, i.e. if some index is out of bounds for an (m,n) matrix or
// if the dimensions are large relative to the number of entries.
#[allow(non_snake_case)]
pub(crate) fn sortperm_triplets(
    p: &mut [usize],
    work: &mut [usize],
    I: &[usize],
    J: &[usize],
    m: usize,
    n: usize,
) -> bool {
    let nnz = p.len();
    assert_eq!(work.len(), nnz);
    assert_eq!(I.len(), nnz);
    assert_eq!(J.len(), nnz);

    // counting is not worthwhile for very sparse index ranges
    if m.max(n) / 4 > nnz {
        return false;
    }
    if I.iter().any(|&i| i >= m) || J.iter().any(|&j| j >= n) {
        return false;
    }

    let mut next = vec![0usize; m.max(n) + 1];

    // pass 1 : work = entry indices in stable order of their rows
    for &i in I {
        next[i + 1] += 1;
    }
    for i in 0..m {
        next[i + 1] += next[i];
    }
    for (k, &i) in I.iter().enumerate() {
        work[next[i]] = k;
        next[i] += 1;
    }

    // pass 2 : p = work in stable order of their columns
    next[..=n].fill(0);
    for &j in J {
        next[j + 1] += 1;
    }
    for j in 0..n {
        next[j + 1] += next[j];
    }
    for &k in work.iter() {
        let j = J[k];
        p[next[j]] = k;
        next[j] += 1;
    }
    true
}

// PJG: maybe should be a vector trait, but T needs to admit
// non-float types (e.g. usize).  Would require partition of the
// vector math traits into those that require FloatT and those
// that only require Num + Ord.
#[cfg_attr(not(feature = "sdp"), allow(dead_code))]
pub(crate) fn findmax<T>(v: &[T]) -> Option<usize>
where
    T: Num + Copy + Ord,
{
    v.iter()
        .enumerate()
        .max_by_key(|(_, &value)| value)
        .map(|(idx, _)| idx)
}

// -------------
// testing

#[test]
fn test_position_all() {
    let test = [3, 1, 0, 5, 9];
    let idx = test.iter().position_all(|&v| *v > 2);
    assert_eq!(idx, vec![0, 3, 4]);

    let idx: Vec<usize> = test.iter().position_all(|&v| *v == 2);
    assert_eq!(idx, Vec::<usize>::new());
}

#[test]
fn test_permute() {
    let mut x = vec![0; 5];
    let b = [6, 7, 8, 9, 10];
    let p = [2, 4, 1, 3, 0];

    permute(&mut x, &b, &p);

    assert_eq!(x, [8, 10, 7, 9, 6]);
}

#[test]
fn test_ipermute() {
    let mut x = vec![0; 5];
    let b = [8, 10, 7, 9, 6];
    let p = [2, 4, 1, 3, 0];

    ipermute(&mut x, &b, &p);

    assert_eq!(x, [6, 7, 8, 9, 10]);
}

#[test]
fn test_sortperm() {
    let mut p = vec![0usize; 5];
    let v: Vec<isize> = vec![10, 4, -3, 8, -5];
    let vsorted: Vec<isize> = vec![-5, -3, 4, 8, 10];
    sortperm(&mut p, &v);

    for i in 0..v.len() {
        assert_eq!(v[p[i]], vsorted[i]);
    }
}

#[test]
fn test_sortperm_by() {
    let mut p = vec![0usize; 6];
    let v: Vec<isize> = vec![3, 1, 1, 5, 0, 6];
    let ptarg: Vec<usize> = vec![5, 3, 0, 1, 2, 4];

    // sort in descending order should preserve the
    // order of the 1's.   This is different from applying
    // sortperm and then reversing the result.
    sortperm_by(&mut p, &v, |&a, &b| b.cmp(&a));

    for i in 0..v.len() {
        assert_eq!(p[i], ptarg[i]);
    }
}

#[test]
#[allow(non_snake_case)]
fn test_sortperm_triplets() {
    // repeated positions must keep their input order, as with the
    // stable comparison sort
    let (m, n) = (7, 5);
    let nnz = 200;
    let mut state = 12345_u64;
    let mut next = |k: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % k
    };
    let I: Vec<usize> = (0..nnz).map(|_| next(m)).collect();
    let J: Vec<usize> = (0..nnz).map(|_| next(n)).collect();

    let mut p = vec![0usize; nnz];
    let mut work = vec![0usize; nnz];
    assert!(sortperm_triplets(&mut p, &mut work, &I, &J, m, n));

    let mut pref = vec![0usize; nnz];
    let idx: Vec<usize> = (0..nnz).collect();
    sortperm_by(&mut pref, &idx, |&a, &b| {
        J[a].cmp(&J[b]).then(I[a].cmp(&I[b]))
    });
    assert_eq!(p, pref);

    // out of bounds indices are left to the caller
    assert!(!sortperm_triplets(&mut p, &mut work, &I, &J, m - 1, n));
    assert!(!sortperm_triplets(&mut p, &mut work, &I, &J, m, n - 1));
}
