import Foundation
import CoreGraphics

final class FluidSmokeSimulation {
    let n: Int
    let size: Int
    let dt: Float = 0.1
    let diff: Float = 0.00001
    let visc: Float = 0.00001
    let buoyancyForce: Float = 2.8
    let vorticityStrength: Float = 24.0

    private var u: [Float]
    private var v: [Float]
    private var uPrev: [Float]
    private var vPrev: [Float]
    private var dens: [Float]
    private var densPrev: [Float]
    private var temp: [Float]
    private var tempPrev: [Float]
    private var curl: [Float]

    init(gridSize: Int = 96) {
        self.n = gridSize
        self.size = (gridSize + 2) * (gridSize + 2)
        self.u = Array(repeating: 0, count: size)
        self.v = Array(repeating: 0, count: size)
        self.uPrev = Array(repeating: 0, count: size)
        self.vPrev = Array(repeating: 0, count: size)
        self.dens = Array(repeating: 0, count: size)
        self.densPrev = Array(repeating: 0, count: size)
        self.temp = Array(repeating: 0, count: size)
        self.tempPrev = Array(repeating: 0, count: size)
        self.curl = Array(repeating: 0, count: size)
    }

    @inline(__always)
    private func ix(_ x: Int, _ y: Int) -> Int {
        x + (n + 2) * y
    }

    func injectSource(gx: Int, gy: Int, radius: Int = 4, densityAdd: Float = 0.6, tempAdd: Float = 0.8, fx: Float = 0, fy: Float = -1.2) {
        for dy in -radius...radius {
            for dx in -radius...radius where dx * dx + dy * dy <= radius * radius {
                let x = gx + dx
                let y = gy + dy
                guard x >= 1 && x <= n && y >= 1 && y <= n else { continue }
                let idx = ix(x, y)
                dens[idx] = min(2.5, dens[idx] + densityAdd)
                temp[idx] = min(3.0, temp[idx] + tempAdd)
                u[idx] += fx
                v[idx] += fy
            }
        }
    }

    func step() {
        injectSource(gx: n / 2, gy: n - 6, radius: 5, densityAdd: 0.25, tempAdd: 0.4, fx: 0, fy: -0.9)

        applyBuoyancyAndVorticity()

        diffuse(b: 1, x: &uPrev, x0: u, rate: visc)
        diffuse(b: 2, x: &vPrev, x0: v, rate: visc)
        project(velX: &uPrev, velY: &vPrev, p: &u, div: &v)

        advect(b: 1, d: &u, d0: uPrev, velX: uPrev, velY: vPrev)
        advect(b: 2, d: &v, d0: vPrev, velX: uPrev, velY: vPrev)
        project(velX: &u, velY: &v, p: &uPrev, div: &vPrev)

        diffuse(b: 0, x: &densPrev, x0: dens, rate: diff)
        advect(b: 0, d: &dens, d0: densPrev, velX: u, velY: v)

        diffuse(b: 0, x: &tempPrev, x0: temp, rate: diff * 1.5)
        advect(b: 0, d: &temp, d0: tempPrev, velX: u, velY: v)
    }

    private func setBnd(b: Int, x: inout [Float]) {
        for i in 1...n {
            x[ix(0, i)]     = (b == 1) ? -x[ix(1, i)] : x[ix(1, i)]
            x[ix(n + 1, i)] = (b == 1) ? -x[ix(n, i)] : x[ix(n, i)]
            x[ix(i, 0)]     = (b == 2) ? -x[ix(i, 1)] : x[ix(i, 1)]
            x[ix(i, n + 1)] = (b == 2) ? -x[ix(i, n)] : x[ix(i, n)]
        }
        x[ix(0, 0)]         = 0.5 * (x[ix(1, 0)] + x[ix(0, 1)])
        x[ix(0, n + 1)]     = 0.5 * (x[ix(1, n + 1)] + x[ix(0, n)])
        x[ix(n + 1, 0)]     = 0.5 * (x[ix(n, 0)] + x[ix(n + 1, 1)])
        x[ix(n + 1, n + 1)] = 0.5 * (x[ix(n, n + 1)] + x[ix(n + 1, n)])
    }

    private func linSolve(b: Int, x: inout [Float], x0: [Float], a: Float, c: Float, iter: Int = 14) {
        let invC = 1.0 / c
        for _ in 0..<iter {
            for j in 1...n {
                for i in 1...n {
                    x[ix(i, j)] = (x0[ix(i, j)] + a * (
                        x[ix(i - 1, j)] + x[ix(i + 1, j)] +
                        x[ix(i, j - 1)] + x[ix(i, j + 1)]
                    )) * invC
                }
            }
            setBnd(b: b, x: &x)
        }
    }

    private func diffuse(b: Int, x: inout [Float], x0: [Float], rate: Float) {
        let a = dt * rate * Float(n * n)
        linSolve(b: b, x: &x, x0: x0, a: a, c: 1.0 + 4.0 * a)
    }

    private func advect(b: Int, d: inout [Float], d0: [Float], velX: [Float], velY: [Float]) {
        let dt0 = dt * Float(n)
        for j in 1...n {
            for i in 1...n {
                var x = Float(i) - dt0 * velX[ix(i, j)]
                var y = Float(j) - dt0 * velY[ix(i, j)]
                x = min(max(x, 0.5), Float(n) + 0.5)
                y = min(max(y, 0.5), Float(n) + 0.5)

                let i0 = Int(x), i1 = i0 + 1
                let j0 = Int(y), j1 = j0 + 1
                let s1 = x - Float(i0), s0 = 1.0 - s1
                let t1 = y - Float(j0), t0 = 1.0 - t1

                d[ix(i, j)] =
                    s0 * (t0 * d0[ix(i0, j0)] + t1 * d0[ix(i0, j1)]) +
                    s1 * (t0 * d0[ix(i1, j0)] + t1 * d0[ix(i1, j1)])
            }
        }
        setBnd(b: b, x: &d)
    }

    private func applyBuoyancyAndVorticity() {
        for j in 1...n {
            for i in 1...n {
                let idx = ix(i, j)
                let forceY = -buoyancyForce * (0.65 * temp[idx] + 0.35 * dens[idx])
                v[idx] += dt * forceY
                temp[idx] *= 0.992
                dens[idx] *= 0.996
            }
        }

        for j in 1...n {
            for i in 1...n {
                let dvdx = (v[ix(i + 1, j)] - v[ix(i - 1, j)]) * 0.5
                let dudy = (u[ix(i, j + 1)] - u[ix(i, j - 1)]) * 0.5
                curl[ix(i, j)] = abs(dvdx - dudy)
            }
        }

        for j in 2..<n {
            for i in 2..<n {
                var dwx = (curl[ix(i + 1, j)] - curl[ix(i - 1, j)]) * 0.5
                var dwy = (curl[ix(i, j + 1)] - curl[ix(i, j - 1)]) * 0.5
                let len = hypot(dwx, dwy) + 1e-6
                dwx /= len
                dwy /= len

                let idx = ix(i, j)
                let dvdx = (v[ix(i + 1, j)] - v[ix(i - 1, j)]) * 0.5
                let dudy = (u[ix(i, j + 1)] - u[ix(i, j - 1)]) * 0.5
                let vort = dvdx - dudy

                u[idx] += dt * vorticityStrength * (dwy * vort)
                v[idx] += dt * vorticityStrength * (-dwx * vort)
            }
        }
    }

    private func project(velX: inout [Float], velY: inout [Float], p: inout [Float], div: inout [Float]) {
        for j in 1...n {
            for i in 1...n {
                div[ix(i, j)] = -0.5 * (
                    velX[ix(i + 1, j)] - velX[ix(i - 1, j)] +
                    velY[ix(i, j + 1)] - velY[ix(i, j - 1)]
                ) / Float(n)
                p[ix(i, j)] = 0
            }
        }
        setBnd(b: 0, x: &div)
        setBnd(b: 0, x: &p)
        linSolve(b: 0, x: &p, x0: div, a: 1, c: 4, iter: 14)

        for j in 1...n {
            for i in 1...n {
                velX[ix(i, j)] -= 0.5 * Float(n) * (p[ix(i + 1, j)] - p[ix(i - 1, j)])
                velY[ix(i, j)] -= 0.5 * Float(n) * (p[ix(i, j + 1)] - p[ix(i, j - 1)])
            }
        }
        setBnd(b: 1, x: &velX)
        setBnd(b: 2, x: &velY)
    }

    func makeCGImage() -> CGImage? {
        let dim = n + 2
        var rgba = [UInt8](repeating: 255, count: dim * dim * 4)
        for j in 0..<dim {
            for i in 0..<dim {
                let d = min(1.0, dens[ix(i, j)])
                let p = (i + j * dim) * 4
                rgba[p]     = UInt8(11.0 + d * 225.0)
                rgba[p + 1] = UInt8(15.0 + d * 232.0)
                rgba[p + 2] = UInt8(25.0 + d * 230.0)
                rgba[p + 3] = 255
            }
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: dim,
            height: dim,
            bitsPerComponent: 8,
            bytesPerRow: dim * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        return ctx.makeImage()
    }
}
