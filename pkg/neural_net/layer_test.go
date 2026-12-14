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

	if l.weights.M != inputSize {
		t.Fatalf("invalid number of weights per neuron: %d != %d\nweights matrix:\n%s", l.weights.M, inputSize, l.weights.String())
	}
	if l.weights.N != neuronCount {
		t.Fatalf("invalid number of neurons in weights: %d != %d\nweights matrix:\n%s", l.weights.N, neuronCount, l.weights.String())
	}
	if l.biases.N != neuronCount {
		t.Fatalf("invalid number of biases: %d != %d\nbiases matrix:\n%s", l.biases.N, neuronCount, l.biases.String())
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
	z, a, err := l.forward(input)
	if err != nil {
		t.Fatal("failed to do sigmoid forward pass:", err)
	}
	if z == nil || a == nil {
		t.Fatal("forward pass returned nil z or a")
	}
	if z.M != 1 || z.N != neuronCount || a.M != 1 || a.N != neuronCount {
		t.Fatalf("unexpected output shapes: z %dx%d, a %dx%d, want 1x%d", z.M, z.N, a.M, a.N, neuronCount)
	}
}
