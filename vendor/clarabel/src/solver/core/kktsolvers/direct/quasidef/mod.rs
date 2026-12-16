use crate::{algebra::*, solver::core::kktsolvers::HasLinearSolverInfo};

//ldl linear solvers kept in a submodule (not flattened)
pub mod ldlsolvers;

//flatten direct KKT module structure
mod datamaps;
mod directldlkktsolver;
mod kkt_assembly;
use datamaps::*;
pub use directldlkktsolver::*;
use kkt_assembly::*;

pub trait DirectLDLSolverReqs {
    fn required_matrix_shape() -> MatrixTriangle
    where
        Self: Sized;
}
pub trait DirectLDLSolver<T: FloatT>: DirectLDLSolverReqs + HasLinearSolverInfo {
    fn update_values(&mut self, index: &[usize], values: &[T]);
    fn scale_values(&mut self, index: &[usize], scale: T);
    #[allow(dead_code)] //PJG: could be removed.
    fn offset_values(&mut self, index: &[usize], offset: T, signs: &[i8]);
    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]);
    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool;

    // Solvers that factor a symmetric permutation of the KKT matrix
    // may expose that permutation `p` here.  They must then also implement
    // `solve_permuted`, which works on vectors v' in permuted coordinates,
    // i.e. v'[i] = v[p[i]].   Calling `solve_permuted` on b' must leave
    // exactly the values x' that `solve` would produce for x from b.
    // It takes a shared reference and needs no workspace beyond its
    // argument, so that independent right hand sides can be solved for
    // on different threads.
    fn permutation(&self) -> Option<&[usize]> {
        None
    }
    fn solve_permuted(&self, _x: &mut [T]) {
        unreachable!("solve_permuted requires a solver that exposes its permutation");
    }

    /// Returns `false` if [`refactor`](DirectLDLSolver::refactor) ignores the
    /// matrix passed to it and only uses the data it has received through
    /// `update_values`, `scale_values` and `offset_values`.   Callers may then
    /// skip writing temporary modifications into that matrix.
    fn refactor_reads_kkt(&self) -> bool {
        true
    }

    /// Optional support for repeated updates of the same set of entries.
    /// If this returns `Some(mapped)`, then `update_values_mapped(&mapped, values)`
    /// must have the same effect as `update_values(index, values)`.
    fn map_indices(&self, _index: &[usize]) -> Option<Vec<usize>> {
        None
    }

    /// See [`map_indices`](DirectLDLSolver::map_indices).  Only called with
    /// indices that were produced by `map_indices` on the same solver.
    fn update_values_mapped(&mut self, _mapped: &[usize], _values: &[T]) {
        unimplemented!("solver does not provide mapped indices");
    }
}
