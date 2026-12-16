use super::{FloatT, ScalarMath, VectorMath};
use itertools::izip;
use std::borrow::Borrow;
use std::iter::zip;

impl<T: FloatT> VectorMath<T> for [T] {
    #[inline]
    fn copy_from(&mut self, src: &[T]) -> &mut Self {
        self.copy_from_slice(src);
        self
    }

    #[inline]
    fn select(&self, index: &[bool]) -> Vec<T> {
        assert_eq!(self.len(), index.len());
        zip(self, index)
            .filter(|(_x, &b)| b)
            .map(|(&x, _b)| x)
            .collect()
    }

    #[inline]
    fn scalarop(&mut self, op: impl Fn(T) -> T) -> &mut Self {
        for x in &mut *self {
            *x = op(*x);
        }
        self
    }

    #[inline]
    fn scalarop_from(&mut self, op: impl Fn(T) -> T, v: &[T]) -> &mut Self {
        for (x, v) in zip(&mut *self, v) {
            *x = op(*v);
        }
        self
    }

    #[inline]
    fn translate(&mut self, c: T) -> &mut Self {
        //NB: translate is a scalar shift of all variables and is
        //used only in the NN cone to force vectors into R^n_+
        self.scalarop(|x| x + c)
    }

    #[inline]
    fn set(&mut self, c: T) -> &mut Self {
        self.fill(c);
        self
    }

    #[inline]
    fn scale(&mut self, c: T) -> &mut Self {
        self.scalarop(|x| x * c)
    }

    #[inline]
    fn recip(&mut self) -> &mut Self {
        self.scalarop(T::recip)
    }

    #[inline]
    fn sqrt(&mut self) -> &mut Self {
        self.scalarop(T::sqrt)
    }

    #[inline]
    fn rsqrt(&mut self) -> &mut Self {
        self.scalarop(|x| T::recip(T::sqrt(x)))
    }

    #[inline]
    fn negate(&mut self) -> &mut Self {
        self.scalarop(|x| -x)
    }

    #[inline]
    fn hadamard(&mut self, y: &[T]) -> &mut Self {
        zip(&mut *self, y).for_each(|(x, y)| *x *= *y);
        self
    }

    #[inline]
    fn clip(&mut self, min_thresh: T, max_thresh: T) -> &mut Self {
        self.scalarop(|x| x.clip(min_thresh, max_thresh))
    }

    #[inline]
    fn normalize(&mut self) -> T {
        let norm = self.norm();
        if norm.is_zero() {
            return T::zero();
        }
        self.scale(norm.recip());
        norm
    }

    #[inline]
    fn dot(&self, y: &[T]) -> T {
        zip(self, y).fold(T::zero(), |acc, (&x, &y)| acc + x * y)
    }

    #[inline]
    fn dot_shifted(z: &[T], s: &[T], dz: &[T], ds: &[T], α: T) -> T {
        assert_eq!(z.len(), s.len());
        assert_eq!(z.len(), dz.len());
        assert_eq!(s.len(), ds.len());

        let mut out = T::zero();
        for (&s, &ds, &z, &dz) in izip!(s, ds, z, dz) {
            let si = s + α * ds;
            let zi = z + α * dz;
            out += si * zi;
        }
        out
    }

    #[inline]
    fn dist(&self, y: &Self) -> T {
        let dist2 = zip(self, y).fold(T::zero(), |acc, (&x, &y)| acc + T::powi(x - y, 2));
        T::sqrt(dist2)
    }

    #[inline]
    fn sum(&self) -> T {
        self.iter().fold(T::zero(), |acc, &x| acc + x)
    }

    #[inline]
    fn sumsq(&self) -> T {
        self.dot(self)
    }

    // 2-norm
    #[inline]
    fn norm(&self) -> T {
        // T::sqrt(self.sumsq()) // not robust
        stable_norm(self.iter())
    }

    //2-norm of elementwise product self.*v
    #[inline]
    fn norm_scaled(&self, v: &[T]) -> T {
        assert_eq!(self.len(), v.len());
        stable_norm(izip!(self, v).map(|(&yi, &vi)| yi * vi))
    }

    // 2-norm of (self + α.dz)
    #[inline]
    fn norm_shifted(&self, dz: &[T], α: T) -> T {
        stable_norm(izip!(self, dz).map(|(&zi, &dzi)| zi + α * dzi))
    }

    // Returns infinity norm
    #[inline]
    fn norm_inf(&self) -> T {
        // Returns NaN if any element is NaN, and otherwise the largest
        // absolute value (zero for an empty vector).
        //
        // The maximum of a set of non-NaN values is exact and does not
        // depend on the order of evaluation, so it is accumulated in
        // several independent lanes.  Unlike a single running maximum this
        // has no loop-carried dependency through every element.
        const LANES: usize = 4;
        let mut out = [T::zero(); LANES];
        let mut nan = [false; LANES];

        let mut chunks = self.chunks_exact(LANES);
        for chunk in &mut chunks {
            for k in 0..LANES {
                let c = chunk[k].abs();
                nan[k] |= c != c;
                out[k] = if c > out[k] { c } else { out[k] };
            }
        }

        let mut norm = T::zero();
        let mut any_nan = false;
        for k in 0..LANES {
            any_nan |= nan[k];
            norm = if out[k] > norm { out[k] } else { norm };
        }
        for &c in chunks.remainder() {
            let c = c.abs();
            any_nan |= c != c;
            norm = if c > norm { c } else { norm };
        }

        if any_nan {
            T::nan()
        } else {
            norm
        }
    }

    // Returns one norm
    #[inline]
    fn norm_one(&self) -> T {
        self.iter().fold(T::zero(), |acc, v| acc + v.abs())
    }

    //inf-norm of elementwise product self.*v
    #[inline]
    fn norm_inf_scaled(&self, v: &Self) -> T {
        assert_eq!(self.len(), v.len());
        zip(self, v).fold(T::zero(), |acc, (&x, &y)| T::max(acc, T::abs(x * y)))
    }

    //
    #[inline]
    fn norm_one_scaled(&self, v: &Self) -> T {
        zip(self, v).fold(T::zero(), |acc, (&x, &y)| acc + T::abs(x * y))
    }

    // max absolute difference (used for unit testing)
    #[inline]
    fn norm_inf_diff(&self, b: &[T]) -> T {
        zip(self, b).fold(T::zero(), |acc, (x, y)| T::max(acc, T::abs(*x - *y)))
    }

    #[inline]
    fn minimum(&self) -> T {
        self.iter().fold(T::infinity(), |r, &s| T::min(r, s))
    }

    #[inline]
    fn maximum(&self) -> T {
        self.iter().fold(-T::infinity(), |r, &s| T::max(r, s))
    }

    #[inline]
    fn mean(&self) -> T {
        let mean = if self.is_empty() {
            T::zero()
        } else {
            let num = self.iter().fold(T::zero(), |r, &s| r + s);
            let den = T::from_usize(self.len()).unwrap();
            num / den
        };
        mean
    }

    #[inline]
    fn is_finite(&self) -> bool {
        self.iter().all(|&x| T::is_finite(x))
    }

    #[inline]
    fn axpby(&mut self, a: T, x: &[T], b: T) -> &mut Self {
        assert_eq!(self.len(), x.len());

        zip(&mut *self, x).for_each(|(y, x)| *y = a * (*x) + b * (*y));
        self
    }

    #[inline]
    fn waxpby(&mut self, a: T, x: &[T], b: T, y: &[T]) -> &mut Self {
        assert_eq!(self.len(), x.len());
        assert_eq!(self.len(), y.len());

        for (w, (x, y)) in zip(&mut *self, zip(x, y)) {
            *w = a * (*x) + b * (*y);
        }
        self
    }
}

// numerically more stable 2-norm that avoids overflow/underflow
#[inline]
fn stable_norm<T, I, B>(x: I) -> T
where
    T: FloatT,
    I: Iterator<Item = B>,
    B: Borrow<T>,
{
    let (scale, sumsq) = x
        .filter(|b| *b.borrow() != T::zero())
        .fold((T::zero(), T::one()), |state, b| {
            stable_norm_step(state, *b.borrow())
        });
    scale * sumsq.sqrt()
}

// one update of the (scale, sumsq) state of stable_norm
// with a nonzero element xi
#[inline(always)]
fn stable_norm_step<T: FloatT>((scale, sumsq): (T, T), xi: T) -> (T, T) {
    let absxi = xi.abs();
    if scale < absxi {
        if scale.is_zero() && sumsq.is_finite() {
            // Shortcut, taken for the first nonzero element.
            // The general expression below gives exactly this:
            // 0 < absxi, so r = 0 / absxi = 0, and for finite
            // sumsq, 1 + sumsq * 0 * 0 = 1.
            (absxi, T::one())
        } else {
            let r = scale / absxi;
            (absxi, T::one() + sumsq * r * r)
        }
    } else {
        let r = absxi / scale;
        (scale, sumsq + r * r)
    }
}

// ---------------------------------------------
// Paired reductions
// ---------------------------------------------
//
// The reductions above add their terms strictly in sequence, so each
// one is limited by the latency of one floating point addition (or by
// the throughput of one division) per element.  The functions below
// evaluate two such reductions in a single loop.  Each of the two
// results is produced by exactly the same sequence of operations as
// in the separate functions, so the values are identical, but the two
// independent chains can overlap in the processor.

/// Computes `(x0.dot(y0), x1.dot(y1))` in a single pass.
pub(crate) fn dot2<T: FloatT>(x0: &[T], y0: &[T], x1: &[T], y1: &[T]) -> (T, T) {
    let n = x0.len();
    if y0.len() != n || x1.len() != n || y1.len() != n {
        return (x0.dot(y0), x1.dot(y1));
    }
    let (mut acc0, mut acc1) = (T::zero(), T::zero());
    for (((&x0, &y0), &x1), &y1) in x0.iter().zip(y0).zip(x1).zip(y1) {
        acc0 = acc0 + x0 * y0;
        acc1 = acc1 + x1 * y1;
    }
    (acc0, acc1)
}

/// Computes `(x0.norm_scaled(v0), x1.norm_scaled(v1))` in a single pass.
pub(crate) fn norm_scaled2<T: FloatT>(x0: &[T], v0: &[T], x1: &[T], v1: &[T]) -> (T, T) {
    let n = x0.len();
    if v0.len() != n || x1.len() != n || v1.len() != n {
        return (x0.norm_scaled(v0), x1.norm_scaled(v1));
    }
    // (scale, sumsq) states of the two norms, as in stable_norm
    let (mut scale0, mut sumsq0) = (T::zero(), T::one());
    let (mut scale1, mut sumsq1) = (T::zero(), T::one());

    for (((&x0, &v0), &x1), &v1) in x0.iter().zip(v0).zip(x1).zip(v1) {
        let (p0, p1) = (x0 * v0, x1 * v1);
        let (abs0, abs1) = (p0.abs(), p1.abs());

        if (p0 != T::zero()) & (p1 != T::zero()) & (abs0 <= scale0) & (abs1 <= scale1) {
            // Common case : both elements are nonzero and neither exceeds
            // the scale of its norm.  This is the second branch of
            // stable_norm_step, written out for both norms side by side
            // so that the two divisions can be carried out together.
            let r0 = abs0 / scale0;
            let r1 = abs1 / scale1;
            sumsq0 = sumsq0 + r0 * r0;
            sumsq1 = sumsq1 + r1 * r1;
        } else {
            // general case, including the zero filter of stable_norm
            if p0 != T::zero() {
                (scale0, sumsq0) = stable_norm_step((scale0, sumsq0), p0);
            }
            if p1 != T::zero() {
                (scale1, sumsq1) = stable_norm_step((scale1, sumsq1), p1);
            }
        }
    }
    (scale0 * sumsq0.sqrt(), scale1 * sumsq1.sqrt())
}
