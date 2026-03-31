use nalgebra::{ComplexField, Const, Matrix, StorageMut};

use crate::model::DiscreteModelSegment;

use super::System;

/// Spherically symmetric stellar oscillation equations with a full rotation term
///
/// Note that this system of equations only contains a single spherical harmonic, and will
/// therefore not be completely valid in a rotating star.
#[derive(Debug, Clone, Copy)]
pub struct Rotating1D {
    ell: f64,
    m: f64,
}

impl Rotating1D {
    /// Create a new [Rotating1D] with the given spherical degree (`ell`) and azimuthal order (`m`)
    pub fn new(ell: u64, m: i64) -> Self {
        Self {
            ell: ell as f64,
            m: m as f64,
        }
    }
}

#[derive(Debug, Clone, Copy)]
/// Radial stellar oscillations
///
/// Simplified system of equations for radial stellar oscillations. This is equivalent to
/// [Rotating1D] (baring floating point errors), but less computationally expensive.
pub struct Radial {}

#[derive(Debug, Clone, Copy)]
/// Structure coefficients needed for adiabatic calculations
pub struct AdiabaticStructureCoefficients {
    /// Logarithmic derivative of the mass coordinate
    pub u: f64,
    /// Negative pressure derivative divided by first adiabatic exponent
    pub v_gamma: f64,
    /// Difference of v_gamma and the density logarithmic derivative
    pub a_star: f64,
    /// Inverse average inner density, scaled by overal average density
    pub c1: f64,
    /// Rotation rate as fraction of critical
    pub rot: f64,
}

impl From<&DiscreteModelSegment> for Vec<AdiabaticStructureCoefficients> {
    fn from(
        DiscreteModelSegment {
            dimensionless: model,
            ..
        }: &DiscreteModelSegment,
    ) -> Vec<AdiabaticStructureCoefficients> {
        (0..model.r_coord.len())
            .map(|index| AdiabaticStructureCoefficients {
                u: model.u[index],
                v_gamma: model.v[index] / model.gamma1[index],
                a_star: model.a_star[index],
                c1: model.c1[index],
                rot: model.rot[index],
            })
            .collect()
    }
}

impl<T: ComplexField + Copy> System<T> for Rotating1D {
    type ModelPoint = AdiabaticStructureCoefficients;
    type N = Const<4>;
    type NInner = Const<2>;

    fn shape(&self) -> Self::N {
        Const
    }

    fn shape_inner(&self) -> Self::NInner {
        Const
    }

    fn shape_outer(&self) -> <Self::N as nalgebra::DimSub<Self::NInner>>::Output {
        Const
    }

    fn eval(
        &self,
        point: Self::ModelPoint,
        delta: f64,
        output: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);
        let two = T::from_subset(&2.);
        let three = T::from_subset(&3.);
        let ell = T::from_subset(&self.ell);
        let delta = T::from_subset(&delta);
        let v_gamma = T::from_subset(&point.v_gamma);
        let u = T::from_subset(&point.u);
        let a_star = T::from_subset(&point.a_star);
        let lambda = ell * (ell + one);

        *output.index_mut((0, 0)) = delta * (v_gamma - one - ell);
        *output.index_mut((0, 1)) = -delta * v_gamma;
        *output.index_mut((0, 2)) = zero;
        *output.index_mut((0, 3)) = zero;

        *output.index_mut((1, 0)) = -delta * a_star;
        *output.index_mut((1, 1)) = delta * (a_star - u + three - ell);
        *output.index_mut((1, 2)) = zero;
        *output.index_mut((1, 3)) = -delta;

        *output.index_mut((2, 0)) = zero;
        *output.index_mut((2, 1)) = zero;
        *output.index_mut((2, 2)) = delta * (three - u - ell);
        *output.index_mut((2, 3)) = delta;

        *output.index_mut((3, 0)) = delta * (u * a_star);
        *output.index_mut((3, 1)) = delta * (u * v_gamma);
        *output.index_mut((3, 2)) = delta * lambda;
        *output.index_mut((3, 3)) = delta * (-u + two - ell);
    }

    #[inline(always)]
    fn add_frequency(
        &self,
        freq: T,
        point: Self::ModelPoint,
        delta: f64,
        output: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);
        let two = T::from_subset(&2.);
        let ell = T::from_subset(&self.ell);
        let delta = T::from_subset(&delta);
        let rot = T::from_subset(&point.rot);
        let c1 = T::from_subset(&point.c1);
        let lambda = ell * (ell + one);

        let dc1 = delta * c1;
        let dlambda = delta * lambda;

        if ell != zero {
            if rot == zero || self.m == 0. {
                let omega_rsq = dlambda / (freq.powi(2) * c1);

                *output.index_mut((0, 1)) += omega_rsq;
                *output.index_mut((0, 2)) += omega_rsq;

                *output.index_mut((1, 0)) += delta * (freq.powi(2) * c1);
            } else {
                let rot = T::from_subset(&self.m) * rot;
                let omega_rsq = (lambda * (freq - rot) + two * rot) * (freq - rot);
                let rel_rot = two * rot / (lambda * (freq - rot) + two * rot);

                *output.index_mut((0, 0)) += -dlambda * rel_rot;
                *output.index_mut((0, 1)) += dlambda.powi(2) / (omega_rsq * dc1);
                *output.index_mut((0, 2)) += dlambda.powi(2) / (omega_rsq * dc1);

                *output.index_mut((1, 1)) += dlambda * rel_rot;
                *output.index_mut((1, 2)) += dlambda * rel_rot;
                *output.index_mut((1, 0)) +=
                    dc1 * (freq - rot).powi(2) * (one - (two * rot).powi(2) / omega_rsq);
            }
        } else {
            *output.index_mut((1, 0)) += dc1 * freq.powi(2);
        }
    }

    fn inner_boundary(
        &self,
        frequency: T,
        inner_point: Self::ModelPoint,
        output: &mut Matrix<T, Self::NInner, Self::N, impl StorageMut<T, Self::NInner, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);
        let two = T::from_subset(&2.);
        let ell = T::from_subset(&self.ell);
        let c1 = T::from_subset(&inner_point.c1);

        if ell != zero {
            let rot = T::from_subset(&(self.m * inner_point.rot));
            let omega2 = (frequency - rot + two * rot / ell) * (frequency - rot);

            *output.index_mut((0, 0)) = c1 * omega2;
        } else {
            *output.index_mut((0, 0)) = c1 * frequency * frequency;
        }

        *output.index_mut((0, 1)) = -ell;
        *output.index_mut((0, 2)) = -ell;
        *output.index_mut((0, 3)) = zero;

        *output.index_mut((1, 0)) = zero;
        *output.index_mut((1, 1)) = zero;
        *output.index_mut((1, 2)) = ell;
        *output.index_mut((1, 3)) = -one;
    }

    fn outer_boundary(
        &self,
        _frequency: T,
        outer_point: Self::ModelPoint,
        output: &mut Matrix<
            T,
            <Self::N as nalgebra::DimSub<Self::NInner>>::Output,
            Self::N,
            impl StorageMut<T, <Self::N as nalgebra::DimSub<Self::NInner>>::Output, Self::N>,
        >,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);

        *output.index_mut((0, 0)) = one;
        *output.index_mut((0, 1)) = -one;
        *output.index_mut((0, 2)) = zero;
        *output.index_mut((0, 3)) = zero;

        *output.index_mut((1, 0)) = T::from_subset(&outer_point.u);
        *output.index_mut((1, 1)) = zero;
        *output.index_mut((1, 2)) = T::from_subset(&self.ell) + one;
        *output.index_mut((1, 3)) = one;
    }

    fn double_point(
        &self,
        inner_point: Self::ModelPoint,
        outer_point: Self::ModelPoint,
        left: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
        right: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);
        let u_inner = T::from_subset(&inner_point.u);
        let u_outer = T::from_subset(&outer_point.u);

        *left.index_mut((0, 0)) = one;
        *left.index_mut((0, 1)) = zero;
        *left.index_mut((0, 2)) = zero;
        *left.index_mut((0, 3)) = zero;

        *left.index_mut((1, 0)) = -u_inner;
        *left.index_mut((1, 1)) = u_inner;
        *left.index_mut((1, 2)) = zero;
        *left.index_mut((1, 3)) = zero;

        *left.index_mut((2, 0)) = zero;
        *left.index_mut((2, 1)) = zero;
        *left.index_mut((2, 2)) = one;
        *left.index_mut((2, 3)) = zero;

        *left.index_mut((3, 0)) = u_inner;
        *left.index_mut((3, 1)) = zero;
        *left.index_mut((3, 2)) = zero;
        *left.index_mut((3, 3)) = one;

        *right.index_mut((0, 0)) = -one;
        *right.index_mut((0, 1)) = zero;
        *right.index_mut((0, 2)) = zero;
        *right.index_mut((0, 3)) = zero;

        *right.index_mut((1, 0)) = u_outer;
        *right.index_mut((1, 1)) = -u_outer;
        *right.index_mut((1, 2)) = zero;
        *right.index_mut((1, 3)) = zero;

        *right.index_mut((2, 0)) = zero;
        *right.index_mut((2, 1)) = zero;
        *right.index_mut((2, 2)) = -one;
        *right.index_mut((2, 3)) = zero;

        *right.index_mut((3, 0)) = -u_outer;
        *right.index_mut((3, 1)) = zero;
        *right.index_mut((3, 2)) = zero;
        *right.index_mut((3, 3)) = -one;
    }
}

impl<T: ComplexField + Copy> System<T> for Radial {
    type ModelPoint = AdiabaticStructureCoefficients;
    type N = Const<2>;
    type NInner = Const<1>;

    fn shape(&self) -> Self::N {
        Const
    }

    fn shape_inner(&self) -> Self::NInner {
        Const
    }

    fn shape_outer(&self) -> <Self::N as nalgebra::DimSub<Self::NInner>>::Output {
        Const
    }

    fn eval(
        &self,
        point: Self::ModelPoint,
        delta: f64,
        output: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let one = T::from_subset(&1.);
        let three = T::from_subset(&3.);
        let delta = T::from_subset(&delta);
        let v_gamma = T::from_subset(&point.v_gamma);
        let u = T::from_subset(&point.u);
        let a_star = T::from_subset(&point.a_star);

        *output.index_mut((0, 0)) = delta * (v_gamma - one);
        *output.index_mut((0, 1)) = -delta * v_gamma;

        *output.index_mut((1, 0)) = delta * (u - a_star);
        *output.index_mut((1, 1)) = delta * (a_star - u + three);
    }

    fn add_frequency(
        &self,
        freq: T,
        point: Self::ModelPoint,
        delta: f64,
        matrix: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let delta = T::from_subset(&delta);
        let c1 = T::from_subset(&point.c1);

        let dc1 = delta * c1;

        *matrix.index_mut((1, 0)) += dc1 * freq.powi(2);
    }

    fn inner_boundary(
        &self,
        frequency: T,
        inner_point: Self::ModelPoint,
        output: &mut Matrix<T, Self::NInner, Self::N, impl StorageMut<T, Self::NInner, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let c1 = T::from_subset(&inner_point.c1);

        *output.index_mut((0, 0)) = c1 * frequency * frequency;
        *output.index_mut((0, 1)) = zero;
    }

    fn outer_boundary(
        &self,
        _frequency: T,
        _outer_point: Self::ModelPoint,
        output: &mut Matrix<
            T,
            <Self::N as nalgebra::DimSub<Self::NInner>>::Output,
            Self::N,
            impl StorageMut<T, <Self::N as nalgebra::DimSub<Self::NInner>>::Output, Self::N>,
        >,
    ) {
        let one = T::from_subset(&1.);

        *output.index_mut((0, 0)) = one;
        *output.index_mut((0, 1)) = -one;
    }

    fn double_point(
        &self,
        inner_point: Self::ModelPoint,
        outer_point: Self::ModelPoint,
        left: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
        right: &mut Matrix<T, Self::N, Self::N, impl StorageMut<T, Self::N, Self::N>>,
    ) {
        let zero = T::from_subset(&0.);
        let one = T::from_subset(&1.);
        let u_inner = T::from_subset(&inner_point.u);
        let u_outer = T::from_subset(&outer_point.u);

        *left.index_mut((0, 0)) = one;
        *left.index_mut((0, 1)) = zero;
        *left.index_mut((1, 0)) = -u_inner;
        *left.index_mut((1, 1)) = u_inner;

        *right.index_mut((0, 0)) = -one;
        *right.index_mut((0, 1)) = zero;
        *right.index_mut((1, 0)) = u_outer;
        *right.index_mut((1, 1)) = -u_outer;
    }
}
