package neuralnet

import (
	"math"
	"math/rand"
	"testing"

	"github.com/lattots/nnfs_go/pkg/util"
)

func validConfig() Config {
	return Config{
		NumEpochs:    1,
		LearningRate: 0.1,
		Loss:         CrossEntropy{},
		Seed:         1,
		LayerConfigs: []*LayerConfig{
			{InputSize: 4, NeuronCount: 3, Activation: ReLUActivation{}, InitType: He},
			{NeuronCount: 2, Activation: SoftmaxActivation{}, InitType: Xavier},
		},
	}
}

func TestNewNetRejectsInvalidConfig(t *testing.T) {
	cases := []struct {
		name   string
		modify func(c *Config)
	}{
		{"nil loss", func(c *Config) { c.Loss = nil }},
		{"no layers", func(c *Config) { c.LayerConfigs = nil }},
		{"nil layer config", func(c *Config) { c.LayerConfigs[1] = nil }},
		{"nil activation", func(c *Config) { c.LayerConfigs[1].Activation = nil }},
		{"first layer without input size", func(c *Config) { c.LayerConfigs[0].InputSize = 0 }},
	}

	if _, err := NewNet(validConfig()); err != nil {
		t.Fatalf("baseline config rejected: %v", err)
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validConfig()
			tc.modify(&c)

			// Recover so a regression back to panicking is reported as a failure, not a crash.
			defer func() {
				if p := recover(); p != nil {
					t.Fatalf("NewNet panicked instead of returning an error: %v", p)
				}
			}()
			if _, err := NewNet(c); err == nil {
				t.Fatal("expected an error, got nil")
			}
		})
	}
}

func TestNewNetLeavesConfigUntouched(t *testing.T) {
	c := validConfig()
	if _, err := NewNet(c); err != nil {
		t.Fatal(err)
	}
	if got := c.LayerConfigs[1].InputSize; got != 0 {
		t.Errorf("NewNet wrote InputSize = %d into the caller's LayerConfig, want it left at 0", got)
	}
}

func TestNewNetSameSeedSameWeights(t *testing.T) {
	a, err := NewNet(validConfig())
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewNet(validConfig())
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.layers {
		for k := range raw(a.layers[i].weights) {
			if raw(a.layers[i].weights)[k] != raw(b.layers[i].weights)[k] {
				t.Fatalf("layer %d weight %d differs between two nets with the same seed", i, k)
			}
		}
	}
}

// TestEvaluateAccuracy builds a net that passes its input straight through, so the predictions
// are known exactly, and checks the accuracy Evaluate reports. Batch size 3 over 4 samples also
// exercises a smaller last batch.
func TestEvaluateAccuracy(t *testing.T) {
	identity := newMat(t, [][]float32{{1, 0}, {0, 1}})
	zeroBias := newMat(t, [][]float32{{0, 0}})
	l, err := newLayer(identity, zeroBias, testLinear{})
	if err != nil {
		t.Fatal(err)
	}
	n := &Net{config: Config{Loss: CrossEntropy{}}, layers: []*layer{l}}

	x := newMat(t, [][]float32{{1, 0}, {0, 1}, {1, 0}, {0, 1}}) // predicted classes: 0, 1, 0, 1
	y := newMat(t, [][]float32{{1, 0}, {0, 1}, {0, 1}, {0, 1}}) // true classes:      0, 1, 1, 1
	acc, err := n.Evaluate(util.NewLoader(util.New(x, y), 3, false))
	if err != nil {
		t.Fatal(err)
	}
	if acc != 0.75 {
		t.Errorf("accuracy = %v, want 0.75", acc)
	}
}

// End-to-end tests: train small networks on toy problems that a correct implementation solves
// reliably. They catch problems the gradient check can't, such as Train not applying updates or
// the data loader feeding the wrong targets. All use a fixed seed and no shuffling, so they are
// deterministic.

// TestTrainXOR: XOR is not linearly separable, so this needs the hidden layer to work.
// Two-class softmax + cross-entropy is used until binary cross-entropy exists (TODO task 1).
func TestTrainXOR(t *testing.T) {
	x := newMat(t, [][]float32{{0, 0}, {0, 1}, {1, 0}, {1, 1}})
	y := newMat(t, [][]float32{{1, 0}, {0, 1}, {0, 1}, {1, 0}})

	net, err := NewNet(Config{
		NumEpochs:    1000,
		LearningRate: 0.5,
		Loss:         CrossEntropy{},
		Seed:         3,
		LayerConfigs: []*LayerConfig{
			{InputSize: 2, NeuronCount: 8, Activation: ReLUActivation{}, InitType: He},
			{NeuronCount: 2, Activation: SoftmaxActivation{}, InitType: Xavier},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := net.Train(util.NewLoader(util.New(x, y), 4, false)); err != nil {
		t.Fatal(err)
	}

	pred := net.Predict(x)
	predM, predN := pred.Dims()
	_, yN := y.Dims()
	for i := range predM {
		p := raw(pred)[i*predN : (i+1)*predN]
		want := raw(y)[i*yN : (i+1)*yN]
		if argmax(p) != argmax(want) {
			t.Errorf("sample %v: predicted %v, want class %d", raw(x)[i*2:i*2+2], p, argmax(want))
		}
	}
	if loss := lossAt(t, net, x, y); loss > 0.1 {
		t.Errorf("final loss %.4f, want < 0.1", loss)
	}
}

// TestTrainThreeClasses: three well-separated Gaussian clusters. Accuracy is measured on a
// separate test set generated the same way, so the net must generalize, not memorize.
func TestTrainThreeClasses(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	train := blobs(t, r, 150)
	test := blobs(t, r, 60)

	net, err := NewNet(Config{
		NumEpochs:    30,
		LearningRate: 0.1,
		Loss:         CrossEntropy{},
		Seed:         5,
		LayerConfigs: []*LayerConfig{
			{InputSize: 2, NeuronCount: 16, Activation: ReLUActivation{}, InitType: He},
			{NeuronCount: 3, Activation: SoftmaxActivation{}, InitType: Xavier},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := net.Train(util.NewLoader(train, 10, false)); err != nil {
		t.Fatal(err)
	}

	acc, err := net.Evaluate(util.NewLoader(test, 10, false))
	if err != nil {
		t.Fatal(err)
	}
	if acc < 0.95 {
		t.Errorf("test accuracy %.3f, want >= 0.95", acc)
	}
}

// TestTrainLinearRegression: y = 2x + 1 with one linear neuron and MSE is plain linear
// regression, so training must recover the exact weight and bias.
// Uses testLinear and testMSE until the real Linear and MSE exist (TODO task 1).
func TestTrainLinearRegression(t *testing.T) {
	const samples = 20
	xs := make([][]float32, samples)
	ys := make([][]float32, samples)
	for i := range samples {
		v := -1 + 2*float32(i)/float32(samples-1)
		xs[i] = []float32{v}
		ys[i] = []float32{2*v + 1}
	}

	net, err := NewNet(Config{
		NumEpochs:    300,
		LearningRate: 0.5,
		Loss:         testMSE{},
		Seed:         1,
		LayerConfigs: []*LayerConfig{
			{InputSize: 1, NeuronCount: 1, Activation: testLinear{}, InitType: Xavier},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := net.Train(util.NewLoader(util.New(newMat(t, xs), newMat(t, ys)), samples, false)); err != nil {
		t.Fatal(err)
	}

	w, b := raw(net.layers[0].weights)[0], raw(net.layers[0].biases)[0]
	if math.Abs(float64(w-2)) > 1e-3 || math.Abs(float64(b-1)) > 1e-3 {
		t.Errorf("learned y = %.4fx + %.4f, want y = 2x + 1", w, b)
	}
}

// blobs returns n samples from three Gaussian clusters, one-hot labelled. Classes are
// interleaved so that every mini-batch contains all three, even without shuffling.
func blobs(t *testing.T, r *rand.Rand, n int) *util.Dataset {
	t.Helper()
	centers := [3][2]float32{{0, 0}, {3, 0}, {0, 3}}
	xs := make([][]float32, n)
	ys := make([][]float32, n)
	for i := range n {
		c := i % 3
		xs[i] = []float32{
			centers[c][0] + 0.5*float32(r.NormFloat64()),
			centers[c][1] + 0.5*float32(r.NormFloat64()),
		}
		ys[i] = make([]float32, 3)
		ys[i][c] = 1
	}
	return util.New(newMat(t, xs), newMat(t, ys))
}

func argmax(v []float32) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// Ensure the test helpers keep satisfying the public interfaces.
var (
	_ Activation = testLinear{}
	_ Loss       = testMSE{}
)
