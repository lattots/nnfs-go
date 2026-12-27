package neuralnet

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lattots/gonum/mat"
)

// TestActivationBackward checks each activation's Backward on its own, against a numerical
// derivative of its Forward. A failure here points at one activation instead of the whole net.
func TestActivationBackward(t *testing.T) {
	cases := []struct {
		name string
		act  Activation
	}{
		{"relu", ReLUActivation{}},
		{"sigmoid", SigmoidActivation{}},
		{"softmax", SoftmaxActivation{}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			z := randMat(r, 3, 4, -2, 2)
			// Keep z away from ReLU's kink at 0, where the derivative is undefined.
			for i, v := range raw(z) {
				if math.Abs(float64(v)) < 0.1 {
					raw(z)[i] = 0.5
				}
			}
			dA := randMat(r, 3, 4, -1, 1)

			got := tc.act.Backward(z, tc.act.Forward(z), dA)

			// Numerically, dL/dz_k = Σ_j dA_j · ∂a_j/∂z_k. Nudge z_k and see how every a_j moves.
			const eps = 1e-2
			for k := range raw(z) {
				orig := raw(z)[k]
				raw(z)[k] = orig + eps
				plus := tc.act.Forward(z)
				raw(z)[k] = orig - eps
				minus := tc.act.Forward(z)
				raw(z)[k] = orig

				var want float64
				for j := range raw(dA) {
					want += float64(raw(dA)[j]) * float64(raw(plus)[j]-raw(minus)[j]) / (2 * eps)
				}
				if !closeEnough(float64(raw(got)[k]), want, 1e-3, 1e-2) {
					t.Errorf("dZ[%d] = %.6f, numerical %.6f", k, raw(got)[k], want)
				}
			}
		})
	}
}

func TestSoftmaxForward(t *testing.T) {
	z := newMat(t, [][]float32{
		{0, float32(math.Log(3))}, // e^0 : e^ln3 = 1 : 3
		{1000, 1000},              // would overflow without subtracting the row max
		{-5, 5},
	})
	a := SoftmaxActivation{}.Forward(z)

	aM, aN := a.Dims()
	want := [][]float32{{0.25, 0.75}, {0.5, 0.5}}
	for i, row := range want {
		for j, w := range row {
			if got := raw(a)[i*aN+j]; !closeEnough(float64(got), float64(w), 1e-6, 0) {
				t.Errorf("a[%d][%d] = %v, want %v", i, j, got, w)
			}
		}
	}

	for i := range aM {
		var sum float64
		for j := range aN {
			v := raw(a)[i*aN+j]
			if math.IsNaN(float64(v)) || v < 0 || v > 1 {
				t.Fatalf("row %d: value %v is not a probability", i, v)
			}
			sum += float64(v)
		}
		if !closeEnough(sum, 1, 1e-6, 0) {
			t.Errorf("row %d sums to %v, want 1", i, sum)
		}
	}
}

// TestSoftmaxForwardStrideView passes a column slice of a larger matrix (Stride > N), the case
// SoftmaxActivation handles explicitly, and compares the result with a compact copy.
func TestSoftmaxForwardStrideView(t *testing.T) {
	parent := newMat(t, [][]float32{
		{9, 1, 2, 9},
		{9, 3, 0, 9},
	})
	view := parent.Slice(1, 2, 2, 3) // columns 2–3 (1-indexed): {1, 2}, {3, 0}
	compact := newMat(t, [][]float32{{1, 2}, {3, 0}})

	got := SoftmaxActivation{}.Forward(view)
	want := SoftmaxActivation{}.Forward(compact)

	_, gotN := got.Dims()
	if _, gotStride := got.RawData(); gotStride != gotN {
		t.Errorf("result Stride = %d, want %d (compact)", gotStride, gotN)
	}
	for i := range raw(want) {
		if !closeEnough(float64(raw(got)[i]), float64(raw(want)[i]), 1e-7, 0) {
			t.Errorf("element %d = %v, want %v", i, raw(got)[i], raw(want)[i])
		}
	}
}

// TestSoftmaxCrossEntropyIsAMinusY checks the identity that makes softmax + cross-entropy
// cheap: going through CrossEntropy.Gradient and SoftmaxActivation.Backward gives a − y.
// The shortcut in TODO task 2 relies on this.
func TestSoftmaxCrossEntropyIsAMinusY(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	a := SoftmaxActivation{}.Forward(randMat(r, 4, 3, -2, 2))
	y := randOneHot(r, 4, 3)

	dA, err := CrossEntropy{}.Gradient(a, y)
	if err != nil {
		t.Fatal(err)
	}
	got := SoftmaxActivation{}.Backward(nil, a, dA)
	want := mat.Sub(a, y)

	for i := range raw(want) {
		if !closeEnough(float64(raw(got)[i]), float64(raw(want)[i]), 1e-5, 1e-4) {
			t.Errorf("element %d = %v, want a−y = %v", i, raw(got)[i], raw(want)[i])
		}
	}
}

func TestElementwiseForward(t *testing.T) {
	z := newMat(t, [][]float32{{-2, 0, 3}})

	relu := ReLUActivation{}.Forward(z)
	for i, w := range []float32{0, 0, 3} {
		if raw(relu)[i] != w {
			t.Errorf("relu(%v) = %v, want %v", raw(z)[i], raw(relu)[i], w)
		}
	}

	sig := SigmoidActivation{}.Forward(z)
	for i, v := range raw(z) {
		w := 1 / (1 + math.Exp(-float64(v)))
		if !closeEnough(float64(raw(sig)[i]), w, 1e-7, 0) {
			t.Errorf("sigmoid(%v) = %v, want %v", v, raw(sig)[i], w)
		}
	}

	// Extreme inputs must saturate, not produce NaN.
	ext := SigmoidActivation{}.Forward(newMat(t, [][]float32{{-1000, 1000}}))
	if raw(ext)[0] != 0 || raw(ext)[1] != 1 {
		t.Errorf("sigmoid(±1000) = %v, want [0 1]", raw(ext))
	}
}
