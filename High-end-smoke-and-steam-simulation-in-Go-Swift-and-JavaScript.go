package main

import (
	"log"
	"math"

	"github.com/hajimehoshi/ebiten/v2"
)

const (
	gridN      = 128
	gridSize   = (gridN + 2) * (gridN + 2)
	windowW    = 600
	windowH    = 600
	dt         = 0.1
	diffRate   = 0.00001
	viscRate   = 0.00001
	buoyancy   = 2.8
	vorticity  = 25.0
)

func ix(x, y int) int {
	return x + (gridN+2)*y
}

func clamp(val, minVal, maxVal float64) float64 {
	if val < minVal {
		return minVal
	}
	if val > maxVal {
		return maxVal
	}
	return val
}

type FluidSim struct {
	u, v         []float64
	uPrev, vPrev []float64
	dens, dPrev  []float64
	temp, tPrev  []float64
	curl         []float64
	pixels       []byte
	canvasImg    *ebiten.Image
	tickCount    float64
}

func NewFluidSim() *FluidSim {
	dim := gridN + 2
	return &FluidSim{
		u:         make([]float64, gridSize),
		v:         make([]float64, gridSize),
		uPrev:     make([]float64, gridSize),
		vPrev:     make([]float64, gridSize),
		dens:      make([]float64, gridSize),
		dPrev:     make([]float64, gridSize),
		temp:      make([]float64, gridSize),
		tPrev:     make([]float64, gridSize),
		curl:      make([]float64, gridSize),
		pixels:    make([]byte, dim*dim*4),
		canvasImg: ebiten.NewImage(dim, dim),
	}
}

func (s *FluidSim) emitSource() {
	s.tickCount += 0.08
	cx, cy := gridN/2, gridN-6
	for dy := -2; dy <= 2; dy++ {
		for dx := -6; dx <= 6; dx++ {
			if dx*dx+dy*dy <= 36 {
				idx := ix(cx+dx, cy+dy)
				s.dens[idx] = clamp(s.dens[idx]+0.35, 0, 2.5)
				s.temp[idx] = clamp(s.temp[idx]+0.5, 0, 3.0)
				s.v[idx] -= 1.2
				s.u[idx] += math.Sin(s.tickCount+float64(dx)*0.4) * 0.25
			}
		}
	}
}

func setBnd(b int, x []float64) {
	for i := 1; i <= gridN; i++ {
		if b == 1 {
			x[ix(0, i)] = -x[ix(1, i)]
			x[ix(gridN+1, i)] = -x[ix(gridN, i)]
		} else {
			x[ix(0, i)] = x[ix(1, i)]
			x[ix(gridN+1, i)] = x[ix(gridN, i)]
		}
		if b == 2 {
			x[ix(i, 0)] = -x[ix(i, 1)]
			x[ix(i, gridN+1)] = -x[ix(i, gridN)]
		} else {
			x[ix(i, 0)] = x[ix(i, 1)]
			x[ix(i, gridN+1)] = x[ix(i, gridN)]
		}
	}
	x[ix(0, 0)] = 0.5 * (x[ix(1, 0)] + x[ix(0, 1)])
	x[ix(0, gridN+1)] = 0.5 * (x[ix(1, gridN+1)] + x[ix(0, gridN)])
	x[ix(gridN+1, 0)] = 0.5 * (x[ix(gridN, 0)] + x[ix(gridN+1, 1)])
	x[ix(gridN+1, gridN+1)] = 0.5 * (x[ix(gridN, gridN+1)] + x[ix(gridN+1, gridN)])
}

func linSolve(b int, x, x0 []float64, a, c float64, iter int) {
	invC := 1.0 / c
	for k := 0; k < iter; k++ {
		for j := 1; j <= gridN; j++ {
			for i := 1; i <= gridN; i++ {
				x[ix(i, j)] = (x0[ix(i, j)] + a*(
					x[ix(i-1, j)] + x[ix(i+1, j)] +
						x[ix(i, j-1)] + x[ix(i, j+1)])) * invC
			}
		}
		setBnd(b, x)
	}
}

func diffuse(b int, x, x0 []float64, rate float64) {
	a := dt * rate * float64(gridN*gridN)
	linSolve(b, x, x0, a, 1.0+4.0*a, 16)
}

func advect(b int, d, d0, velX, velY []float64) {
	dt0 := dt * float64(gridN)
	for j := 1; j <= gridN; j++ {
		for i := 1; i <= gridN; i++ {
			x := clamp(float64(i)-dt0*velX[ix(i, j)], 0.5, float64(gridN)+0.5)
			y := clamp(float64(j)-dt0*velY[ix(i, j)], 0.5, float64(gridN)+0.5)

			i0 := int(x)
			i1 := i0 + 1
			j0 := int(y)
			j1 := j0 + 1
			s1 := x - float64(i0)
			s0 := 1.0 - s1
			t1 := y - float64(j0)
			t0 := 1.0 - t1

			d[ix(i, j)] =
				s0*(t0*d0[ix(i0, j0)]+t1*d0[ix(i0, j1)]) +
					s1*(t0*d0[ix(i1, j0)]+t1*d0[ix(i1, j1)])
		}
	}
	setBnd(b, d)
}

func (s *FluidSim) applyBuoyancyAndVorticity() {
	for j := 1; j <= gridN; j++ {
		for i := 1; i <= gridN; i++ {
			idx := ix(i, j)
			forceY := -buoyancy * (0.65*s.temp[idx] + 0.35*s.dens[idx])
			s.v[idx] += dt * forceY
			s.temp[idx] *= 0.992
			s.dens[idx] *= 0.996
		}
	}

	for j := 1; j <= gridN; j++ {
		for i := 1; i <= gridN; i++ {
			dvdx := (s.v[ix(i+1, j)] - s.v[ix(i-1, j)]) * 0.5
			dudy := (s.u[ix(i, j+1)] - s.u[ix(i, j-1)]) * 0.5
			s.curl[ix(i, j)] = math.Abs(dvdx - dudy)
		}
	}

	for j := 2; j < gridN; j++ {
		for i := 2; i < gridN; i++ {
			dwx := (s.curl[ix(i+1, j)] - s.curl[ix(i-1, j)]) * 0.5
			dwy := (s.curl[ix(i, j+1)] - s.curl[ix(i, j-1)]) * 0.5
			length := math.Hypot(dwx, dwy) + 1e-6
			dwx /= length
			dwy /= length

			idx := ix(i, j)
			dvdx := (s.v[ix(i+1, j)] - s.v[ix(i-1, j)]) * 0.5
			dudy := (s.u[ix(i, j+1)] - s.u[ix(i, j-1)]) * 0.5
			vort := dvdx - dudy

			s.u[idx] += dt * vorticity * (dwy * vort)
			s.v[idx] += dt * vorticity * (-dwx * vort)
		}
	}
}

func project(velX, velY, p, div []float64) {
	for j := 1; j <= gridN; j++ {
		for i := 1; i <= gridN; i++ {
			div[ix(i, j)] = -0.5 * (
				velX[ix(i+1, j)] - velX[ix(i-1, j)] +
					velY[ix(i, j+1)] - velY[ix(i, j-1)]) / float64(gridN)
			p[ix(i, j)] = 0
		}
	}
	setBnd(0, div)
	setBnd(0, p)
	linSolve(0, p, div, 1, 4, 16)

	for j := 1; j <= gridN; j++ {
		for i := 1; i <= gridN; i++ {
			velX[ix(i, j)] -= 0.5 * float64(gridN) * (p[ix(i+1, j)] - p[ix(i-1, j)])
			velY[ix(i, j)] -= 0.5 * float64(gridN) * (p[ix(i, j+1)] - p[ix(i, j-1)])
		}
	}
	setBnd(1, velX)
	setBnd(2, velY)
}

func (s *FluidSim) Update() error {
	s.emitSource()
	s.applyBuoyancyAndVorticity()

	diffuse(1, s.uPrev, s.u, viscRate)
	diffuse(2, s.vPrev, s.v, viscRate)
	project(s.uPrev, s.vPrev, s.u, s.v)

	advect(1, s.u, s.uPrev, s.uPrev, s.vPrev)
	advect(2, s.v, s.vPrev, s.uPrev, s.vPrev)
	project(s.u, s.v, s.uPrev, s.vPrev)

	diffuse(0, s.dPrev, s.dens, diffRate)
	advect(0, s.dens, s.dPrev, s.u, s.v)

	diffuse(0, s.tPrev, s.temp, diffRate*1.5)
	advect(0, s.temp, s.tPrev, s.u, s.v)

	return nil
}

func (s *FluidSim) Draw(screen *ebiten.Image) {
	dim := gridN + 2
	for j := 0; j < dim; j++ {
		for i := 0; i < dim; i++ {
			d := clamp(s.dens[ix(i, j)], 0, 1.0)
			t := clamp(s.temp[ix(i, j)]*0.35, 0, 1.0)
			p := (i + j*dim) * 4
			s.pixels[p] = byte(11 + d*215 + t*25)
			s.pixels[p+1] = byte(15 + d*225 + t*20)
			s.pixels[p+2] = byte(25 + d*230)
			s.pixels[p+3] = 255
		}
	}
	s.canvasImg.WritePixels(s.pixels)

	op := &ebiten.DrawImageOptions{}
	scaleX := float64(windowW) / float64(dim)
	scaleY := float64(windowH) / float64(dim)
	op.GeoM.Scale(scaleX, scaleY)
	screen.DrawImage(s.canvasImg, op)
}

func (s *FluidSim) Layout(_, _ int) (int, int) {
	return windowW, windowH
}

func main() {
	ebiten.SetWindowSize(windowW, windowH)
	ebiten.SetWindowTitle("Serious Smoke & Steam Simulator (Go)")
	if err := ebiten.RunGame(NewFluidSim()); err != nil {
		log.Fatal(err)
	}
}
u
