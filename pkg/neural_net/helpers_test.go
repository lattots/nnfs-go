package neuralnet

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lattots/gonum/mat"
)

// Shared helpers for the neuralnet tests.

// newMat builds a compact matrix (Stride == N) from rows.
func newMat(t testing.TB, rows [][]float32) *mat.Mat[float32] {
	t.Helper()
	m, err := mat.New(rows)
	if err != nil {
		t.Fatalf("building matrix: %v", err)
	}
	return m
}

// randMat returns an m×n matrix with values drawn uniformly from [lo, hi).
func randMat(r *rand.Rand, m, n int, lo, hi float32) *mat.Mat[float32] {
	data := make([]float32, m*n)
	for i := range data {
		data[i] = lo + (hi-lo)*r.Float32()
	}
	return &mat.Mat[float32]{M: m, N: n, Stride: n, Data: data}
}

// randOneHot returns m one-hot rows with n classes, each class chosen at random.
func randOneHot(r *rand.Rand, m, n int) *mat.Mat[float32] {
	data := make([]float32, m*n)
	for i := range m {
		data[i*n+r.Intn(n)] = 1
	}
	return &mat.Mat[float32]{M: m, N: n, Stride: n, Data: data}
}

// closeEnough reports whether got and want agree within an absolute plus a relative tolerance.
func closeEnough(got, want, absTol, relTol float64) bool {
	return math.Abs(got-want) <= absTol+relTol*max(math.Abs(got), math.Abs(want))
}

// testLinear is the identity activation. It stands in for the Linear activation
// from TODO task 1; replace it with the real one once that exists.
type testLinear struct{}

func (testLinear) Forward(z *mat.Mat[float32]) *mat.Mat[float32] { return mat.Scale(z, 1) }

func (testLinear) Backward(_, _, dA *mat.Mat[float32]) *mat.Mat[float32] { return mat.Scale(dA, 1) }

// testMSE is ½·Σ(a−y)² per sample, averaged over the batch, so its per-sample gradient is a − y.
// It stands in for the MSE loss from TODO task 1; replace it with the real one once that exists.
type testMSE struct{}

func (testMSE) Value(a, y *mat.Mat[float32]) (float32, error) {
	var sum float64
	for i := range a.M {
		for j := range a.N {
			d := float64(a.Data[i*a.Stride+j] - y.Data[i*y.Stride+j])
			sum += 0.5 * d * d
		}
	}
	return float32(sum / float64(a.M)), nil
}

func (testMSE) Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error) {
	return mat.Subtract(a, y), nil
}
