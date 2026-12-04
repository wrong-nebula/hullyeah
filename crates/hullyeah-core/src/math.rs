use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    #[inline]
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self / l
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    #[inline]
    pub fn get(self, axis: usize) -> f64 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        let inv = 1.0 / s;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn size(&self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }

    pub fn diagonal(&self) -> f64 {
        self.size().len()
    }

    pub fn center(&self) -> Vec3 {
        if self.is_valid() {
            (self.min + self.max) * 0.5
        } else {
            Vec3::ZERO
        }
    }

    pub fn volume(&self) -> f64 {
        let s = self.size();
        (s.x * s.y * s.z).max(0.0)
    }
}

/// 4x4 symmetric matrix stored as 10 upper-triangular floats for Garland-Heckbert QEM.
/// Layout: [m00, m01, m02, m03, m11, m12, m13, m22, m23, m33].
#[derive(Debug, Clone, Copy, Default)]
pub struct SymMat4 {
    pub m: [f64; 10],
}

impl SymMat4 {
    pub fn zero() -> Self {
        Self { m: [0.0; 10] }
    }

    /// Fundamental error quadric `K_p = p * p^T` for plane `ax + by + cz + d = 0`.
    pub fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self {
            m: [
                a * a, a * b, a * c, a * d,
                b * b, b * c, b * d,
                c * c, c * d,
                d * d,
            ],
        }
    }

    pub fn add(&self, o: &Self) -> Self {
        let mut out = [0.0; 10];
        for i in 0..10 {
            out[i] = self.m[i] + o.m[i];
        }
        Self { m: out }
    }

    pub fn scale(&self, s: f64) -> Self {
        let mut out = [0.0; 10];
        for i in 0..10 {
            out[i] = self.m[i] * s;
        }
        Self { m: out }
    }

    /// Evaluate `v^T * Q * v` for homogeneous point `[x, y, z, 1]`.
    pub fn eval(&self, v: Vec3) -> f64 {
        let q = &self.m;
        let x = v.x;
        let y = v.y;
        let z = v.z;
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }

    /// Solve the 3x3 upper-left linear system `A * v = -b` for the optimal QEM collapse point.
    pub fn solve_optimal(&self) -> Option<Vec3> {
        let q = &self.m;
        let a00 = q[0]; let a01 = q[1]; let a02 = q[2];
        let a11 = q[4]; let a12 = q[5]; let a22 = q[7];

        let det = a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv = 1.0 / det;
        let b0 = -q[3];
        let b1 = -q[6];
        let b2 = -q[8];

        let c00 = a11 * a22 - a12 * a12;
        let c01 = -(a01 * a22 - a12 * a02);
        let c02 = a01 * a12 - a11 * a02;
        let c11 = a00 * a22 - a02 * a02;
        let c12 = -(a00 * a12 - a01 * a02);
        let c22 = a00 * a11 - a01 * a01;

        let x = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
        let y = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
        let z = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            Some(Vec3::new(x, y, z))
        } else {
            None
        }
    }
}

/// Column-major 4x4 affine/homogeneous transform matrix (matches glTF 2.0 `node.matrix` layout).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub m: [f64; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    /// Compose glTF `T * R * S` where `rot` is `[x, y, z, w]` unit quaternion.
    pub fn from_trs(t: [f64; 3], rot: [f64; 4], s: [f64; 3]) -> Self {
        let len = (rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2] + rot[3] * rot[3]).sqrt();
        let (x, y, z, w) = if len > 1e-12 {
            (rot[0] / len, rot[1] / len, rot[2] / len, rot[3] / len)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };
        let x2 = x + x;
        let y2 = y + y;
        let z2 = z + z;
        let xx = x * x2;
        let xy = x * y2;
        let xz = x * z2;
        let yy = y * y2;
        let yz = y * z2;
        let zz = z * z2;
        let wx = w * x2;
        let wy = w * y2;
        let wz = w * z2;

        Self {
            m: [
                (1.0 - (yy + zz)) * s[0],
                (xy + wz) * s[0],
                (xz - wy) * s[0],
                0.0,
                (xy - wz) * s[1],
                (1.0 - (xx + zz)) * s[1],
                (yz + wx) * s[1],
                0.0,
                (xz + wy) * s[2],
                (yz - wx) * s[2],
                (1.0 - (xx + yy)) * s[2],
                0.0,
                t[0],
                t[1],
                t[2],
                1.0,
            ],
        }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [0.0; 16];
        for c in 0..4 {
            for r in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[k * 4 + r] * rhs.m[c * 4 + k];
                }
                out[c * 4 + r] = sum;
            }
        }
        Self { m: out }
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let m = &self.m;
        Vec3::new(
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
        )
    }

    /// Determinant of the upper-left 3x3 linear block (negative => mirrored transform).
    pub fn det3(&self) -> f64 {
        let m = &self.m;
        m[0] * (m[5] * m[10] - m[9] * m[6])
            - m[4] * (m[1] * m[10] - m[9] * m[2])
            + m[8] * (m[1] * m[6] - m[5] * m[2])
    }
}

/// Compute 3 orthonormal principal axes (eigenvectors of a 3x3 symmetric covariance matrix)
/// via cyclic Jacobi rotations. Returns axes sorted from largest to smallest eigenvalue.
pub fn pca_axes(points: &[Vec3]) -> [Vec3; 3] {
    let default = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    if points.len() < 3 {
        return default;
    }
    let mut mean = Vec3::ZERO;
    for &p in points {
        mean = mean + p;
    }
    mean = mean / (points.len() as f64);

    let mut a = [[0.0_f64; 3]; 3];
    for &p in points {
        let d = p - mean;
        a[0][0] += d.x * d.x;
        a[0][1] += d.x * d.y;
        a[0][2] += d.x * d.z;
        a[1][1] += d.y * d.y;
        a[1][2] += d.y * d.z;
        a[2][2] += d.z * d.z;
    }
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..18 {
        // Pick largest off-diagonal element
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (mut p, mut q, mut max_off) = (0, 1, 0.0);
        for &(i, j) in &pairs {
            let val = a[i][j].abs();
            if val > max_off {
                max_off = val;
                p = i;
                q = j;
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| {
        a[j][j]
            .partial_cmp(&a[i][i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut axes = [Vec3::ZERO; 3];
    for (k, &col) in order.iter().enumerate() {
        let ax = Vec3::new(v[0][col], v[1][col], v[2][col]).norm();
        axes[k] = if ax.len_sq() > 1e-12 { ax } else { default[k] };
    }
    axes
}
