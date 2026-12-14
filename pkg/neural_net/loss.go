package neuralnet

import (
	"fmt"
	"math"

	"github.com/lattots/gonum/mat"
)

type Loss interface {
	Value(a, y *mat.Mat[float32]) (float32, error)
	Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error)
}

const probEps = 1e-7

type CrossEntropy struct{}

func (CrossEntropy) Value(a, y *mat.Mat[float32]) (float32, error) {
	if a.M != y.M || a.N != y.N {
		return 0, fmt.Errorf("shape mismatch: a %dx%d, y %dx%d", a.M, a.N, y.M, y.N)
	}
	var sum float64
	for i := range a.M {
		ar := a.Data[i*a.Stride : i*a.Stride+a.N]
		yr := y.Data[i*y.Stride : i*y.Stride+y.N]
		for j := range ar {
			if yr[j] != 0 {
				sum -= float64(yr[j]) * math.Log(float64(max(ar[j], probEps)))
			}
		}
	}
	return float32(sum / float64(a.M)), nil // mean over the batch
}

func (CrossEntropy) Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error) {
	if a.M != y.M || a.N != y.N {
		return nil, fmt.Errorf("shape mismatch: a %dx%d, y %dx%d", a.M, a.N, y.M, y.N)
	}
	g := make([]float32, a.M*a.N)
	for i := range a.M {
		ar := a.Data[i*a.Stride : i*a.Stride+a.N]
		yr := y.Data[i*y.Stride : i*y.Stride+y.N]
		for j := range ar {
			g[i*a.N+j] = -yr[j] / max(ar[j], probEps) // per sample, no batch division
		}
	}
	return &mat.Mat[float32]{M: a.M, N: a.N, Stride: a.N, Data: g}, nil
}
