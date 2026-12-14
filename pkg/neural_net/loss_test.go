package neuralnet

import (
	"math"
	"math/rand"
	"testing"
)

func TestCrossEntropyValue(t *testing.T) {
	a := newMat(t, [][]float32{
		{0.25, 0.75},
		{0.5, 0.5},
	})
	y := newMat(t, [][]float32{
		{0, 1},
		{1, 0},
	})
	got, err := CrossEntropy{}.Value(a, y)
	if err != nil {
		t.Fatal(err)
	}
	// Per sample: −ln(0.75) and −ln(0.5). Value is their mean, not their sum.
	want := (-math.Log(0.75) - math.Log(0.5)) / 2
	if !closeEnough(float64(got), want, 1e-6, 0) {
		t.Errorf("Value = %v, want %v", got, want)
	}
}

// TestCrossEntropyGradientMatchesValue enforces the batch-scaling contract: Value is the batch
// mean, and Gradient is the per-sample gradient. So the numerical derivative of Value with
// respect to one entry of a, multiplied by the batch size, must equal Gradient at that entry.
// A Gradient that also divided by the batch size would be off by exactly that factor.
func TestCrossEntropyGradientMatchesValue(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	const batch = 4
	a := randMat(r, batch, 3, 0.1, 0.9)
	y := randOneHot(r, batch, 3)

	grad, err := CrossEntropy{}.Gradient(a, y)
	if err != nil {
		t.Fatal(err)
	}

	const eps = 1e-3
	for k := range a.Data {
		orig := a.Data[k]
		a.Data[k] = orig + eps
		plus, _ := CrossEntropy{}.Value(a, y)
		a.Data[k] = orig - eps
		minus, _ := CrossEntropy{}.Value(a, y)
		a.Data[k] = orig

		want := float64(plus-minus) / (2 * eps) * batch
		if !closeEnough(float64(grad.Data[k]), want, 1e-2, 1e-2) {
			t.Errorf("Gradient[%d] = %v, numerical (×batch) %v", k, grad.Data[k], want)
		}
	}
}

// TestCrossEntropyClampsZeroProbability: a predicted probability of exactly 0 for the true class
// must give a large but finite loss and gradient, not Inf or NaN.
func TestCrossEntropyClampsZeroProbability(t *testing.T) {
	a := newMat(t, [][]float32{{0, 1}})
	y := newMat(t, [][]float32{{1, 0}})

	v, err := CrossEntropy{}.Value(a, y)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsInf(float64(v), 0) || math.IsNaN(float64(v)) {
		t.Errorf("Value = %v, want finite", v)
	}

	g, err := CrossEntropy{}.Gradient(a, y)
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range g.Data {
		if math.IsInf(float64(x), 0) || math.IsNaN(float64(x)) {
			t.Errorf("Gradient[%d] = %v, want finite", i, x)
		}
	}
}

func TestCrossEntropyShapeMismatch(t *testing.T) {
	a := newMat(t, [][]float32{{0.5, 0.5}})
	y := newMat(t, [][]float32{{1, 0, 0}})

	if _, err := (CrossEntropy{}).Value(a, y); err == nil {
		t.Error("Value: expected an error for mismatched shapes")
	}
	if _, err := (CrossEntropy{}).Gradient(a, y); err == nil {
		t.Error("Gradient: expected an error for mismatched shapes")
	}
}
