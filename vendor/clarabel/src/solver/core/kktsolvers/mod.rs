#![allow(non_snake_case)]
use super::{cones::CompositeCone, CoreSettings};
use crate::algebra::*;

pub mod direct;

pub trait KKTSolver<T: FloatT>: HasLinearSolverInfo {
    fn update(&mut self, cones: &CompositeCone<T>, settings: &CoreSettings<T>) -> bool;
    fn setrhs(&mut self, x: &[T], z: &[T]);
    fn solve(
        &mut self,
        x: Option<&mut [T]>,
        z: Option<&mut [T]>,
        settings: &CoreSettings<T>,
    ) -> bool;
    /// Solve the KKT system for two independent right-hand sides.
    ///
    /// Equivalent to `setrhs(a); solve(a); setrhs(b); solve(b)`, which is
    /// also the default implementation.  Implementations may process the
    /// two systems concurrently, but each solution must be produced by
    /// exactly the operation sequence of a lone [`solve`](Self::solve).
    /// Returns the success flag of each solve; a left-hand side is only
    /// written when its own solve succeeded.
    #[allow(clippy::type_complexity)]
    fn solve_two(
        &mut self,
        rhs_a: (&[T], &[T]),
        lhs_a: (Option<&mut [T]>, Option<&mut [T]>),
        rhs_b: (&[T], &[T]),
        lhs_b: (Option<&mut [T]>, Option<&mut [T]>),
        settings: &CoreSettings<T>,
    ) -> (bool, bool) {
        self.setrhs(rhs_a.0, rhs_a.1);
        let ok_a = self.solve(lhs_a.0, lhs_a.1, settings);
        self.setrhs(rhs_b.0, rhs_b.1);
        let ok_b = self.solve(lhs_b.0, lhs_b.1, settings);
        (ok_a, ok_b)
    }
    fn update_P(&mut self, P: &CscMatrix<T>);
    fn update_A(&mut self, A: &CscMatrix<T>);
}

pub trait HasLinearSolverInfo {
    fn linear_solver_info(&self) -> LinearSolverInfo;
}
#[repr(C)]
#[derive(Debug, Default, Clone)]
/// Linear subsolver information.
///
pub struct LinearSolverInfo {
    /// Name of the linear solver that was used
    pub name: String,
    /// Number of threads used by solver
    pub threads: usize,
    /// Whether the solver used a direct factorisation method
    pub direct: bool,
    /// Number of nonzeros in the linear system
    pub nnzA: usize, // nnz in A for A = LDL^T
    /// Number of nonzeros in the factored system
    pub nnzL: usize, // nnz in L for A = LDL^T
}
