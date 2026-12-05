use super::*;
use crate::solver::core::{
    cones::{CompositeCone, Cone},
    kktsolvers::{direct::*, *},
    traits::{KKTSystem, Settings},
    StepDirection,
};

use crate::algebra::*;

// We require Send/Sync here to allow pyo3 builds to share
// solver objects between threads.

type BoxedKKTSolver<T> = Box<dyn KKTSolver<T> + Send + Sync>;

/// Standard-form solver type implementing the [`KKTSystem`](crate::solver::core::traits::KKTSystem) trait
pub struct DefaultKKTSystem<T> {
    kktsolver: BoxedKKTSolver<T>,

    // solution vector for constant part of KKT solves
    x1: Vec<T>,
    z1: Vec<T>,

    // solution vector for general KKT solves
    x2: Vec<T>,
    z2: Vec<T>,

    // work vectors for assembling/dissambling vectors
    workx: Vec<T>,
    workz: Vec<T>,
    work_conic: Vec<T>,

    // right-hand side (x part) of the constant KKT solve, captured by
    // `update` and consumed by the next `solve`
    const_rhs_x: Vec<T>,

    // true when `update` has refactored the KKT matrix but the constant
    // solve for (x2,z2) has not been carried out yet
    const_solve_pending: bool,

    // Terms of the Δτ denominator that depend only on (x2,z2) and the
    // problem data: <q,x2>, <b,z2> and x2'Px2.  They are evaluated once
    // per constant solve and reused by every `solve` that uses the same
    // (x2,z2), instead of being recomputed from identical inputs.
    q_dot_x2: T,
    b_dot_z2: T,
    quad_x2: T,
}

impl<T> DefaultKKTSystem<T>
where
    T: FloatT,
{
    /// Create a new KKT system solver
    pub fn new(
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> Self {
        let (m, n) = (data.m, data.n);

        //here we allow scope for different KKT solvers, e.g.
        //direct vs indirect, different QR based direct methods
        //etc.   For now, we only have direct / LDL based
        let kktsolver = if settings.direct_kkt_solver {
            Box::new(DirectLDLKKTSolver::<T>::new(
                &data.P,
                &data.A,
                cones,
                m,
                n,
                settings.core(),
            ))
        } else {
            panic!("Indirect and other solve strategies not yet supported.");
        };

        //the LHS constant part of the reduced solve
        let x1 = vec![T::zero(); n];
        let z1 = vec![T::zero(); m];

        //the LHS for other solves
        let x2 = vec![T::zero(); n];
        let z2 = vec![T::zero(); m];

        //workspace compatible with (x,z)
        let workx = vec![T::zero(); n];
        let workz = vec![T::zero(); m];

        //additional conic workspace vector compatible with s and z
        let work_conic = vec![T::zero(); m];

        let const_rhs_x = vec![T::zero(); n];

        Self {
            kktsolver,
            x1,
            z1,
            x2,
            z2,
            workx,
            workz,
            work_conic,
            const_rhs_x,
            const_solve_pending: false,
            q_dot_x2: T::zero(),
            b_dot_z2: T::zero(),
            quad_x2: T::zero(),
        }
    }
}

impl<T> HasLinearSolverInfo for DefaultKKTSystem<T>
where
    T: FloatT,
{
    fn linear_solver_info(&self) -> LinearSolverInfo {
        self.kktsolver.linear_solver_info()
    }
}

impl<T> KKTSystem<T> for DefaultKKTSystem<T>
where
    T: FloatT,
{
    type D = DefaultProblemData<T>;
    type V = DefaultVariables<T>;
    type C = CompositeCone<T>;
    type SE = DefaultSettings<T>;

    fn update(
        &mut self,
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        // update the linear solver with new cones
        let is_success = self.kktsolver.update(cones, settings.core());

        if !is_success {
            self.const_solve_pending = false;
            return is_success;
        }

        // The KKT solution for the constant terms, (x2,z2), is only ever
        // read by `solve`.  Its computation is therefore deferred to the
        // next call of `solve`, where it is independent of the solve for
        // the variable right-hand side and can share a `solve_two` call
        // with it.  The right-hand side is captured now, exactly as the
        // immediate solve would have formed it: workx .= -q (the `b` part
        // is `data.b`, which does not change between `update` and `solve`).
        // If the solve fails, the failure is reported by `solve` instead.
        self.workx.axpby(-T::one(), &data.q, T::zero()); //workx .= -q
        self.const_rhs_x.copy_from(&self.workx);
        self.const_solve_pending = true;

        is_success

        //PJG is_success should be a Result in rust
    }

    fn solve(
        &mut self,
        lhs: &mut DefaultVariables<T>,
        rhs: &DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        cones: &mut CompositeCone<T>,
        step_direction: StepDirection,
        settings: &DefaultSettings<T>,
    ) -> bool {
        let (x1, z1) = (&mut self.x1, &mut self.z1);
        let (workx, workz) = (&mut self.workx, &mut self.workz);

        // solve for (x1,z1)
        // -----------
        workx.copy_from(&rhs.x);

        // compute the vector c in the step equation HₛΔz + Δs = -c,
        // with shortcut in affine case
        let Δs_const_term = &mut self.work_conic;

        match step_direction {
            StepDirection::Affine => {
                Δs_const_term.copy_from(&variables.s);
            }
            StepDirection::Combined => {
                cones.Δs_from_Δz_offset(Δs_const_term, &rhs.s, &mut lhs.z, &variables.z);
            }
        }

        workz.waxpby(T::one(), Δs_const_term, -T::one(), &rhs.z);

        // ---------------------------------------------------
        // this solves the variable part of reduced KKT system
        let is_success = if self.const_solve_pending {
            // also carry out the deferred solve for the constant terms
            self.const_solve_pending = false;
            let (ok_const, ok_var) = self.kktsolver.solve_two(
                (&self.const_rhs_x, &data.b),
                (Some(&mut self.x2), Some(&mut self.z2)),
                (workx, workz),
                (Some(x1), Some(z1)),
                settings.core(),
            );
            if ok_const {
                // (x2,z2) are new: refresh the terms derived from them
                self.q_dot_x2 = data.q.dot(&self.x2);
                self.b_dot_z2 = data.b.dot(&self.z2);
                self.quad_x2 = data.P.sym_up().quad_form(&self.x2, &self.x2);
            } else {
                // A failed constant solve used to be detected in `update`,
                // which left workx holding its right-hand side.  The next
                // `update` forms -q + 0 * workx, whose zero signs depend on
                // that content, so put it back.
                workx.copy_from(&self.const_rhs_x);
            }
            ok_const && ok_var
        } else {
            self.kktsolver.setrhs(workx, workz);
            self.kktsolver.solve(Some(x1), Some(z1), settings.core())
        };
        if !is_success {
            return false;
        }
        let (x2, z2) = (&self.x2, &self.z2); //from constant solve, so not mut
        let (q_dot_x2, b_dot_z2, quad_x2) = (self.q_dot_x2, self.b_dot_z2, self.quad_x2);

        // solve for Δτ.
        // -----------
        // Numerator first
        let ξ = workx;
        ξ.axpby(T::recip(variables.τ), &variables.x, T::zero());

        // The inner products with x2 and z2 are those cached at the
        // constant solve.
        let dot_q_x1 = data.q.dot(x1);
        let dot_b_z1 = data.b.dot(z1);

        let two: T = (2.).as_T();
        let tau_num = rhs.τ - rhs.κ / variables.τ
            + dot_q_x1
            + dot_b_z1
            + two * data.P.sym_up().quad_form(ξ, x1);

        // offset ξ for the quadratic form in the denominator
        let ξ_minus_x2 = ξ; //alias to ξ, same as workx
        ξ_minus_x2.axpby(-T::one(), x2, T::one());

        let mut tau_den = variables.κ / variables.τ - q_dot_x2 - b_dot_z2;
        tau_den += data.P.sym_up().quad_form(ξ_minus_x2, ξ_minus_x2) - quad_x2;

        // solve for (Δx,Δz)
        // -----------
        lhs.τ = tau_num / tau_den;
        lhs.x.waxpby(T::one(), x1, lhs.τ, x2);
        lhs.z.waxpby(T::one(), z1, lhs.τ, z2);

        // solve for Δs
        // -------------
        //  compute the linear term HₛΔz, where Hs = WᵀW for symmetric
        //  cones and Hs = μH(z) for asymmetric cones
        cones.mul_Hs(&mut lhs.s, &lhs.z, workz);
        lhs.s.axpby(-T::one(), Δs_const_term, -T::one()); // lhs.s = -(lhs.s+Δs_const_term);

        // solve for Δκ
        // --------------
        lhs.κ = -(rhs.κ + variables.κ * lhs.τ) / variables.τ;

        // we don't check the validity of anything
        // after the KKT solve, so just return is_success
        // without further validation
        is_success
    }

    fn solve_initial_point(
        &mut self,
        variables: &mut DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        let mut is_success;

        if data.P.nnz() == 0 {
            // LP initialization
            // solve with [0;b] as a RHS to get (x,-s) initializers
            // zero out any sparse cone variables at end
            self.workx.fill(T::zero());
            self.workz.copy_from(&data.b);
            self.kktsolver.setrhs(&self.workx, &self.workz);
            is_success = self.kktsolver.solve(
                Some(&mut variables.x),
                Some(&mut variables.s),
                settings.core(),
            );
            variables.s.negate();

            if !is_success {
                return is_success;
            }

            // solve with [-q;0] as a RHS to get z initializer
            // zero out any sparse cone variables at end
            self.workx.axpby(-T::one(), &data.q, T::zero());
            self.workz.fill(T::zero());

            self.kktsolver.setrhs(&self.workx, &self.workz);
            is_success = self
                .kktsolver
                .solve(None, Some(&mut variables.z), settings.core());
        } else {
            //QP initialization
            self.workx.scalarop_from(|q| -q, &data.q);
            self.workz.copy_from(&data.b);
            self.kktsolver.setrhs(&self.workx, &self.workz);
            is_success = self.kktsolver.solve(
                Some(&mut variables.x),
                Some(&mut variables.z),
                settings.core(),
            );
            variables.s.scalarop_from(|z| -z, &variables.z);
        }
        is_success
    }
}

impl<T> DefaultKKTSystem<T>
where
    T: FloatT,
{
    pub(crate) fn update_P(&mut self, P: &CscMatrix<T>) {
        self.kktsolver.update_P(P);
    }

    pub(crate) fn update_A(&mut self, A: &CscMatrix<T>) {
        self.kktsolver.update_A(A);
    }
}
