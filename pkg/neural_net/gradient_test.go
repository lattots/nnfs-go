package neuralnet

import (
	"fmt"
	"math"
	"math/rand"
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
		batchSize = 4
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
				{NeuronCount: 2, Activation: ReLUActivation{}, InitType: He},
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
			lossFn := func() float64 { return lossAt(t, net, x, y) }

			for i, l := range net.layers {
				checkParams(t, fmt.Sprintf("layer %d weights", i), l.weights, wGrads[i], lossFn)
				checkParams(t, fmt.Sprintf("layer %d biases", i), l.biases, bGrads[i], lossFn)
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

// checkParams nudges each element of p by ±eps, measures the loss change with a central
// difference, and compares that with the analytic gradient in grad.
func checkParams(t *testing.T, name string, p, grad *mat.Mat[float32], loss func() float64) {
	t.Helper()
	// float32 arithmetic limits how small eps can be: below ~1e-3 rounding noise in the
	// loss dominates the difference. 1e-2 keeps the central-difference error around 1e-4.
	const (
		eps    = 1e-2
		absTol = 1e-3
		relTol = 2e-2
	)

	var largest float64
	for k := range p.Data {
		orig := p.Data[k]
		p.Data[k] = orig + eps
		plus := loss()
		p.Data[k] = orig - eps
		minus := loss()
		p.Data[k] = orig

		numeric := (plus - minus) / (2 * eps)
		analytic := float64(grad.Data[k])
		largest = max(largest, math.Abs(analytic))

		if !closeEnough(analytic, numeric, absTol, relTol) {
			t.Errorf("%s[%d]: backprop gradient %.6f, numerical %.6f", name, k, analytic, numeric)
		}
	}

	// A network whose gradients are all zero (for example, every ReLU dead) would pass the
	// comparison without testing anything.
	if largest < 1e-6 {
		t.Errorf("%s: all gradients are ~0, so the check proves nothing; change the seed or inputs", name)
	}
}
