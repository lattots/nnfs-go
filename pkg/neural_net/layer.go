package neuralnet

import (
	"fmt"
	"math/rand"

	"github.com/lattots/gonum/mat"
)

type LayerConfig struct {
	InputSize   int
	NeuronCount int
	Activation  Activation
	InitType    InitializationType
}

type layer struct {
	weights    *mat.Mat[float32]
	biases     *mat.Mat[float32]
	activation Activation
}

func (l *layer) forward(input *mat.Mat[float32]) (z, a *mat.Mat[float32], err error) {
	z, err = mat.Dot(input, l.weights)
	if err != nil {
		return nil, nil, fmt.Errorf("multiplying inputs by weights: %w", err)
	}
	z = mat.AddRowVector(z, l.biases)
	a = l.activation.Forward(z)
	return z, a, nil
}

func newLayer(weights, biases *mat.Mat[float32], act Activation) (*layer, error) {
	if weights == nil || biases == nil {
		return nil, fmt.Errorf("weights or biases are nil")
	}
	if weights.M == 0 || weights.N == 0 || biases.M == 0 || biases.N == 0 {
		return nil, fmt.Errorf("weights or biases have zero dimensions")
	}
	if weights.N != biases.N {
		return nil, fmt.Errorf("N of weights is not equal to N of biases")
	}
	if biases.M != 1 {
		return nil, fmt.Errorf("there is more than one set of biases")
	}

	return &layer{
		weights:    weights,
		biases:     biases,
		activation: act,
	}, nil
}

func newRandomLayer(config *LayerConfig, r *rand.Rand) (*layer, error) {
	weights, err := randomMatrix(config.InputSize, config.NeuronCount, config.InitType, r.Int())
	if err != nil {
		return nil, err
	}
	biases, err := mat.Zeros[float32](1, config.NeuronCount)
	if err != nil {
		return nil, err
	}
	return newLayer(weights, biases, config.Activation)
}
