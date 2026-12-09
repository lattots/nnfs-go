package neuralnet

import (
	"fmt"
	"math/rand"

	"github.com/lattots/gonum/mat"
)

type layer struct {
	weights        *mat.Mat[float32]
	biases         *mat.Mat[float32]
	activationType activationFunctionType
}

func (l *layer) forward(input *mat.Mat[float32]) (*mat.Mat[float32], error) {
	layerInput, err := mat.Dot(input, l.weights)
	if err != nil {
		return nil, fmt.Errorf("error calculating layer input: %w", err)
	}

	layerBias := addBias(layerInput, l.biases)

	layerActivations, err := mat.Zeros[float32](layerBias.M, layerBias.N)
	if err != nil {
		return nil, fmt.Errorf("error creating layer activations matrix: %w", err)
	}

	activationFunction := getActivationFunc(l.activationType)

	layerActivations = mat.Map(layerBias, activationFunction)

	return layerActivations, nil
}

func newLayer(weights, biases *mat.Mat[float32], activationType activationFunctionType) (*layer, error) {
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
		weights:        weights,
		biases:         biases,
		activationType: activationType,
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
	return newLayer(weights, biases, config.ActivationType)
}

type LayerConfig struct {
	InputSize      int
	NeuronCount    int
	ActivationType activationFunctionType
	InitType       InitializationType
}

// forwardPreActivation calculates the weighted sum plus bias (z = input * weights + bias).
func (l *layer) forwardPreActivation(input *mat.Mat[float32]) (*mat.Mat[float32], error) {
	// z = input * weights
	z, err := mat.Dot(input, l.weights)
	if err != nil {
		return nil, fmt.Errorf("error multiplying input by weights: %w", err)
	}

	// z = z + bias
	// The addBias function broadcasts the bias vector to each row of the matrix z.
	z = addBias(z, l.biases)

	return z, nil
}

func (l *layer) forwardActivation(z *mat.Mat[float32]) (*mat.Mat[float32], error) {
	activationFunction := getActivationFunc(l.activationType)

	a := mat.Map(z, activationFunction)

	return a, nil
}
