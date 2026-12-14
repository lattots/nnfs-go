package neuralnet

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/lattots/gonum/mat"
)

// TestGradientCheck compares the gradients that backpropagation produces with
// gradients measured numerically by nudging every weight and bias by ±eps and
// watching how the loss changes. If forward, backward, an activation's Backward,
// a loss's Gradient or the batch scaling is wrong, the two disagree.
func TestGradientCheck(t *testing.T) {
	const (
		inputSize = 3
		batchSize = 8
	)

	oneHot := func(r *rand.Rand, m, n int) *mat.Mat[float32] { return randOneHot(r, m, n) }
	uniform := func(r *rand.Rand, m, n int) *mat.Mat[float32] { return randMat(r, m, n, -1, 1) }
	unit := func(r *rand.Rand, m, n int) *mat.Mat[float32] { return randMat(r, m, n, 0, 1) }

	cases := []struct {
		name   string
		layers []LayerConfig
		loss   Loss
		target func(r *rand.Rand, m, n int) *mat.Mat[float32]
	}{
		{
			name: "relu-relu-softmax/cross-entropy",
			layers: []LayerConfig{
				{InputSize: inputSize, NeuronCount: 5, Activation: ReLUActivation{}, InitType: He},
				{NeuronCount: 4, Activation: ReLUActivation{}, InitType: He},
				{NeuronCount: 3, Activation: SoftmaxActivation{}, InitType: Xavier},
			},
			loss:   CrossEntropy{},
			target: oneHot,
		},
		{
			name: "sigmoid-sigmoid-softmax/cross-entropy",
			layers: []LayerConfig{
				{InputSize: inputSize, NeuronCount: 5, Activation: SigmoidActivation{}, InitType: Xavier},
				{NeuronCount: 4, Activation: SigmoidActivation{}, InitType: Xavier},
				{NeuronCount: 3, Activation: SoftmaxActivation{}, InitType: Xavier},
			},
			loss:   CrossEntropy{},
			target: oneHot,
		},
		{
			name: "relu-sigmoid/mse",
			layers: []LayerConfig{
				{InputSize: inputSize, NeuronCount: 5, Activation: ReLUActivation{}, InitType: He},
				{NeuronCount: 2, Activation: SigmoidActivation{}, InitType: Xavier},
			},
			loss:   testMSE{},
			target: unit,
		},
		{
			name: "sigmoid-linear/mse",
			layers: []LayerConfig{
				{InputSize: inputSize, NeuronCount: 5, Activation: SigmoidActivation{}, InitType: Xavier},
				{NeuronCount: 2, Activation: testLinear{}, InitType: Xavier},
			},
			loss:   testMSE{},
			target: uniform,
		},
		{
			name: "relu-relu-relu/mse",
			layers: []LayerConfig{
				{InputSize: inputSize, NeuronCount: 5, Activation: ReLUActivation{}, InitType: He},
				{NeuronCount: 4, Activation: ReLUActivation{}, InitType: He},
				{NeuronCount: 3, Activation: ReLUActivation{}, InitType: He},
			},
			loss:   testMSE{},
			target: uniform,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			configs := make([]*LayerConfig, len(tc.layers))
			for i := range tc.layers {
				configs[i] = &tc.layers[i]
			}
			net, err := NewNet(Config{LearningRate: 1, Loss: tc.loss, Seed: 42, LayerConfigs: configs})
			if err != nil {
				t.Fatal(err)
			}

			r := rand.New(rand.NewSource(7))
			x := randMat(r, batchSize, inputSize, -1, 1)
			y := tc.target(r, batchSize, tc.layers[len(tc.layers)-1].NeuronCount)

			wGrads, bGrads := analyticGradients(t, net, x, y)
			probe := func() (float64, []bool) { return probeNet(t, net, x, y) }

			var st checkStats
			for i, l := range net.layers {
				var ls checkStats
				ls.add(checkParams(t, fmt.Sprintf("layer %d weights", i), l.weights, wGrads[i], probe))
				ls.add(checkParams(t, fmt.Sprintf("layer %d biases", i), l.biases, bGrads[i], probe))
				// A layer whose verified gradients are all zero (all its ReLUs dead) was not tested.
				if ls.nonzero == 0 {
					t.Errorf("layer %d: no non-zero gradient was verified (dead ReLUs?); change the seed or inputs", i)
				}
				st.add(ls)
			}

			// Guards against a check that passes without testing anything.
			if st.excused > 0 {
				t.Logf("%d of %d parameters excused because their nudge crossed a ReLU kink", st.excused, st.total)
			}
			if st.excused*4 > st.total {
				t.Errorf("%d of %d parameters excused near ReLU kinks; the check covers too little, change the seed or inputs", st.excused, st.total)
			}
		})
	}
}

// analyticGradients runs one backward pass and returns dLoss/dW and dLoss/db for every layer,
// where Loss is the batch mean returned by Loss.Value. The network is left unchanged.
//
// backward does not return gradients; it applies W -= lr·grad. With lr = 1 the gradient is
// recovered as W_before − W_after. backward assigns new matrices, so the old ones are untouched
// and can be put back afterwards.
func analyticGradients(t *testing.T, n *Net, x, y *mat.Mat[float32]) (wGrads, bGrads []*mat.Mat[float32]) {
	t.Helper()
	if n.config.LearningRate != 1 {
		t.Fatal("analyticGradients needs LearningRate == 1")
	}

	oldW := make([]*mat.Mat[float32], len(n.layers))
	oldB := make([]*mat.Mat[float32], len(n.layers))
	for i, l := range n.layers {
		oldW[i], oldB[i] = l.weights, l.biases
	}

	zs, as, err := n.forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := n.backward(y, zs, as); err != nil {
		t.Fatal(err)
	}

	for i, l := range n.layers {
		wGrads = append(wGrads, mat.Subtract(oldW[i], l.weights))
		bGrads = append(bGrads, mat.Subtract(oldB[i], l.biases))
		l.weights, l.biases = oldW[i], oldB[i]
	}
	return wGrads, bGrads
}

// lossAt runs a forward pass and returns the batch-mean loss.
func lossAt(t *testing.T, n *Net, x, y *mat.Mat[float32]) float64 {
	t.Helper()
	_, as, err := n.forward(x)
	if err != nil {
		t.Fatal(err)
	}
	v, err := n.config.Loss.Value(as[len(as)-1], y)
	if err != nil {
		t.Fatal(err)
	}
	return float64(v)
}

// probeNet runs a forward pass and returns the batch-mean loss together with the ReLU
// activation pattern: for every pre-activation feeding a ReLU, whether it is positive.
// If a nudge changes the pattern, the nudge crossed ReLU's kink at 0.
func probeNet(t *testing.T, n *Net, x, y *mat.Mat[float32]) (float64, []bool) {
	t.Helper()
	zs, as, err := n.forward(x)
	if err != nil {
		t.Fatal(err)
	}
	v, err := n.config.Loss.Value(as[len(as)-1], y)
	if err != nil {
		t.Fatal(err)
	}
	var pattern []bool
	for i, l := range n.layers {
		if _, ok := l.activation.(ReLUActivation); !ok {
			continue
		}
		for _, z := range zs[i].Data {
			pattern = append(pattern, z > 0)
		}
	}
	return float64(v), pattern
}

// checkStats counts what checkParams actually verified.
type checkStats struct {
	total   int // parameters looked at
	excused int // mismatches excused because the nudge crossed a ReLU kink
	nonzero int // parameters with a non-negligible gradient that were verified
}

func (s *checkStats) add(o checkStats) {
	s.total += o.total
	s.excused += o.excused
	s.nonzero += o.nonzero
}

// checkParams nudges each element of p by ±eps, measures the loss change with a central
// difference, and compares that with the analytic gradient in grad.
//
// ReLU has a kink at 0: its slope jumps from 0 to 1. If a pre-activation lies within the
// nudge's reach of 0, the +eps and −eps probes land on different sides of the kink, and the
// central difference averages two different slopes. Backprop is right there, but the
// measurement is not. A mismatch is therefore excused when the nudge changed the ReLU
// activation pattern. Parameters whose nudge stays on one side must always match.
func checkParams(t *testing.T, name string, p, grad *mat.Mat[float32], probe func() (float64, []bool)) checkStats {
	t.Helper()
	// eps trades two errors. Larger eps makes the nudge cross ReLU kinks more often (see above).
	// Smaller eps amplifies float32 rounding noise in the loss, which is divided by 2·eps.
	// 1e-3 keeps both well below the tolerances.
	const (
		eps    = 1e-3
		absTol = 1e-3
		relTol = 2e-2
	)

	_, basePattern := probe()

	st := checkStats{total: len(p.Data)}
	for k := range p.Data {
		orig := p.Data[k]
		p.Data[k] = orig + eps
		plus, plusPattern := probe()
		p.Data[k] = orig - eps
		minus, minusPattern := probe()
		p.Data[k] = orig

		numeric := (plus - minus) / (2 * eps)
		analytic := float64(grad.Data[k])

		if closeEnough(analytic, numeric, absTol, relTol) {
			if math.Abs(analytic) > 1e-6 {
				st.nonzero++
			}
			continue
		}
		if !slices.Equal(plusPattern, basePattern) || !slices.Equal(minusPattern, basePattern) {
			st.excused++
			continue
		}
		t.Errorf("%s[%d]: backprop gradient %.6f, numerical %.6f", name, k, analytic, numeric)
	}
	return st
}
