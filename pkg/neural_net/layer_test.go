package neuralnet

import (
	"math/rand"
	"testing"
)

func TestNewRandomLayer(t *testing.T) {
	const (
		inputSize   = 12
		neuronCount = 8
		initType    = Xavier
	)
	conf := &LayerConfig{
		InputSize:   inputSize,
		NeuronCount: neuronCount,
		Activation:  ReLUActivation{},
		InitType:    initType,
	}

	r := rand.New(rand.NewSource(1))
	l, err := newRandomLayer(conf, r)
	if err != nil {
		t.Fatal(err)
	}

	wM, wN := l.weights.Dims()
	_, bN := l.biases.Dims()
	if wM != inputSize {
		t.Fatalf("invalid number of weights per neuron: %d != %d\nweights matrix:\n%s", wM, inputSize, l.weights.String())
	}
	if wN != neuronCount {
		t.Fatalf("invalid number of neurons in weights: %d != %d\nweights matrix:\n%s", wN, neuronCount, l.weights.String())
	}
	if bN != neuronCount {
		t.Fatalf("invalid number of biases: %d != %d\nbiases matrix:\n%s", bN, neuronCount, l.biases.String())
	}
}

func TestSigmoidPass(t *testing.T) {
	const (
		inputSize   = 12
		neuronCount = 8
		initType    = Xavier
	)
	conf := &LayerConfig{
		InputSize:   inputSize,
		NeuronCount: neuronCount,
		Activation:  SigmoidActivation{},
		InitType:    initType,
	}

	r := rand.New(rand.NewSource(1))
	l, err := newRandomLayer(conf, r)
	if err != nil {
		t.Fatal(err)
	}

	input, err := randomMatrix(1, inputSize, initType, r)
	if err != nil {
		t.Fatal(err)
	}
	z, a := l.forward(input)
	if z == nil || a == nil {
		t.Fatal("forward pass returned nil z or a")
	}
	zM, zN := z.Dims()
	aM, aN := a.Dims()
	if zM != 1 || zN != neuronCount || aM != 1 || aN != neuronCount {
		t.Fatalf("unexpected output shapes: z %dx%d, a %dx%d, want 1x%d", zM, zN, aM, aN, neuronCount)
	}
}
