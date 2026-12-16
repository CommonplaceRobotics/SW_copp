//! TOPP3-LP and TOPP3-SOCP implementations using the original crates.io
//! Clarabel 0.11.1 dependency and the original solver sources from `main`.

use clarabel_original::solver::{DefaultSolution, LinearSolverInfo};

use crate::copp::copp3::Topp3Profile;

pub(crate) mod clarabel_constraints;
pub(crate) mod topp3_lp;
pub(crate) mod topp3_socp;

/// Clarabel expert output for the original TOPP3 backends.
pub struct ClarabelExpertInfor3rd {
    pub(crate) result: Option<Topp3Profile>,
    pub(crate) solution: DefaultSolution<f64>,
    pub(crate) linsolver: LinearSolverInfo,
}
