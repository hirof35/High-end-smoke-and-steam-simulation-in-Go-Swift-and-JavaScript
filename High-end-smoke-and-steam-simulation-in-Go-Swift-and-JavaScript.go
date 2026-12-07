package main

import (
	"image/color"
	"log"
	"math"
	"sync"

	"github.com/hajimehoshi/ebiten/v2"
)

const (
	N         = 160
	Size      = (N + 2) * (N + 2)
	dt        = 0.1
	diff      = 0.00001
	visc      = 0.00001
	vorticity = 1.8
)

type FluidSim struct {
	u, v, uPrev, vPrev []float64
	dens, densPrev     []float64
	curl               []float64
	img                *ebiten.Image
	prevX, prevY       int
}

func NewFluidSim() *FluidSim {
	return &FluidSim{
		u: make([]float64, Size), v: make([]float64, Size),
		uPrev: make([]float64, Size), vPrev: make([]float64, Size),
		dens: make([]float64, Size), densPrev: make([]float64, Size),
		curl: make([]float64, Size),
		img:  ebiten.NewImage(N, N),
	}
}

func IX(x, y int) int { return x + (N+2)*y }

func setBnd(b int, x []float64) {
	for i := 1; i <= N; i++ {
		if b == 1 {
			x[IX(0, i)] = -x[IX(1, i)]
			x[IX(N+1, i)] = -x[IX(N, i)]
		} else {
			x[IX(0, i)] = x[IX(1, i)]
			x[IX(N+1, i)] = x[IX(N, i)]
		}
		if b == 2 {
			x[IX(i, 0)] = -x[IX(i, 1)]
			x[IX(i, N+1)] = -x[IX(i, N)]
		} else {
			x[IX(i, 0)] = x[IX(i, 1)]
			x[IX(i, N+1)] = x[IX(i, N)]
		}
	}
}

// Red-Black Gauss-Seidel法による並列ソルバー
func linSolveParallel(b int, x, x0 []float64, a, c float64) {
	cRecip := 1.0 / c
	var wg sync.WaitGroup
	for k := 0; k < 12; k++ {
		for colorPass := 0; colorPass < 2; colorPass++ {
			wg.Add(N)
			for j := 1; j <= N; j++ {
				go func(j int) {
					defer wg.Done()
					start := 1 + ((j + colorPass) % 2)
					for i := start; i <= N; i += 2 {
						x[IX(i, j)] = (x0[IX(i, j)] + a*(x[IX(i-1, j)]+x[IX(i+1, j)]+x[IX(i, j-1)]+x[IX(i, j+1)])) * cRecip
					}
				}(j)
			}
			wg.Wait()
		}
		setBnd(b, x)
	}
}

func (f *FluidSim) advect(b int, d, d0, u, v []float64) {
	dt0 := dt * float64(N)
	var wg sync.WaitGroup
	wg.Add(N)
	for j := 1; j <= N; j++ {
		go func(j int) {
			defer wg.Done()
			for i := 1; i <= N; i++ {
				x := math.Max(0.5, math.Min(float64(N)+0.5, float64(i)-dt0*u[IX(i, j)]))
				y := math.Max(0.5, math.Min(float64(N)+0.5, float64(j)-dt0*v[IX(i, j)]))
				i0, j0 := int(x), int(y)
				i1, j1 := i0+1, j0+1
				s1, t1 := x-float64(i0), y-float64(j0)
				s0, t0 := 1.0-s1, 1.0-t1
				d[IX(i, j)] = s0*(t0*d0[IX(i0, j0)]+t1*d0[IX(i0, j1)]) +
					s1*(t0*d0[IX(i1, j0)]+t1*d0[IX(i1, j1)])
			}
		}(j)
	}
	wg.Wait()
	setBnd(b, d)
}

func (f *FluidSim) project(u, v, p, div []float64) {
	for j := 1; j <= N; j++ {
		for i := 1; i <= N; i++ {
			div[IX(i, j)] = -0.5 * (u[IX(i+1, j)] - u[IX(i-1, j)] + v[IX(i, j+1)] - v[IX(i, j-1)]) / float64(N)
			p[IX(i, j)] = 0
		}
	}
	setBnd(0, div)
	setBnd(0, p)
	linSolveParallel(0, p, div, 1, 4)
	for j := 1; j <= N; j++ {
		for i := 1; i <= N; i++ {
			u[IX(i, j)] -= 0.5 * float64(N) * (p[IX(i+1, j)] - p[IX(i-1, j)])
			v[IX(i, j)] -= 0.5 * float64(N) * (p[IX(i, j+1)] - p[IX(i, j-1)])
		}
	}
	setBnd(1, u)
	setBnd(2, v)
}

func (f *FluidSim) applyVorticity() {
	for j := 1; j <= N; j++ {
		for i := 1; i <= N; i++ {
			duDy := (f.u[IX(i, j+1)] - f.u[IX(i, j-1)]) * 0.5
			dvDx := (f.v[IX(i+1, j)] - f.v[IX(i-1, j)]) * 0.5
			f.curl[IX(i, j)] = dvDx - duDy
		}
	}
	for j := 2; j < N; j++ {
		for i := 2; i < N; i++ {
			dx := math.Abs(f.curl[IX(i+1, j)]) - math.Abs(f.curl[IX(i-1, j)])
			dy := math.Abs(f.curl[IX(i, j+1)]) - math.Abs(f.curl[IX(i, j-1)])
			length := math.Hypot(dx, dy) + 1e-5
			dx /= length
			dy /= length
			f.u[IX(i, j)] += dy * f.curl[IX(i, j)] * vorticity * dt
			f.v[IX(i, j)] -= dx * f.curl[IX(i, j)] * vorticity * dt
		}
	}
}

func (f *FluidSim) Update() error {
	// マウスインタラクション
	mx, my := ebiten.CursorPosition()
	if mx > 1 && mx < N && my > 1 && my < N && ebiten.IsMouseButtonPressed(ebiten.MouseButtonLeft) {
		f.u[IX(mx, my)] += float64(mx-f.prevX) * 3.0
		f.v[IX(mx, my)] += float64(my-f.prevY) * 3.0
		f.dens[IX(mx, my)] += 8.0
	}
	f.prevX, f.prevY = mx, my

	// 蒸気ソース
	for i := N/2 - 5; i <= N/2+5; i++ {
		f.dens[IX(i, N-5)] += 2.5
		f.v[IX(i, N-5)] -= 2.0
	}

	f.applyVorticity()
	aV := dt * visc * float64(N*N)
	linSolveParallel(1, f.uPrev, f.u, aV, 1+4*aV)
	linSolveParallel(2, f.vPrev, f.v, aV, 1+4*aV)
	f.project(f.uPrev, f.vPrev, f.u, f.v)
	f.advect(1, f.u, f.uPrev, f.uPrev, f.vPrev)
	f.advect(2, f.v, f.vPrev, f.uPrev, f.vPrev)
	f.project(f.u, f.v, f.uPrev, f.vPrev)

	aD := dt * diff * float64(N*N)
	linSolveParallel(0, f.densPrev, f.dens, aD, 1+4*aD)
	f.advect(0, f.dens, f.densPrev, f.u, f.v)

	return nil
}

func (f *FluidSim) Draw(screen *ebiten.Image) {
	for j := 1; j <= N; j++ {
		for i := 1; i <= N; i++ {
			idx := IX(i, j)
			f.dens[idx] *= 0.992
			val := uint8(math.Min(255, f.dens[idx]*110))
			f.img.Set(i-1, j-1, color.RGBA{R: val, G: val, B: uint8(math.Min(255, float64(val)*1.05)), A: 255})
		}
	}
	op := &ebiten.DrawImageOptions{}
	op.GeoM.Scale(4, 4) // 640x640に拡大描画
	screen.DrawImage(f.img, op)
}

func (f *FluidSim) Layout(outsideWidth, outsideHeight int) (int, int) {
	return N * 4, N * 4
}

func main() {
	ebiten.SetWindowSize(N*4, N*4)
	ebiten.SetWindowTitle("Go Steam Simulation")
	if err := ebiten.RunGame(NewFluidSim()); err != nil {
		log.Fatal(err)
	}
}
