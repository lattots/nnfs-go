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
	res := mat.Zeros[float32](m, n)
	data := raw(res)
	for i := range data {
		data[i] = lo + (hi-lo)*r.Float32()
	}
	return res
}

// randOneHot returns m one-hot rows with n classes, each class chosen at random.
func randOneHot(r *rand.Rand, m, n int) *mat.Mat[float32] {
	res := mat.Zeros[float32](m, n)
	data := raw(res)
	for i := range m {
		data[i*n+r.Intn(n)] = 1
	}
	return res
}

// raw returns the slice backing m. It shares data with m, and for a compact
// matrix (Stride == N) element (i, j), 0-based, is at index i*N + j.
func raw(m *mat.Mat[float32]) []float32 {
	data, _ := m.RawData()
	return data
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
	aM, aN := a.Dims()
	aData, aStride := a.RawData()
	yData, yStride := y.RawData()
	var sum float64
	for i := range aM {
		for j := range aN {
			d := float64(aData[i*aStride+j] - yData[i*yStride+j])
			sum += 0.5 * d * d
		}
	}
	return float32(sum / float64(aM)), nil
}

func (testMSE) Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error) {
	return mat.Sub(a, y), nil
}
