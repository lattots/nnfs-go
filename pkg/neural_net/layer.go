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

func (l *layer) forward(input *mat.Mat[float32]) (z, a *mat.Mat[float32]) {
	z = mat.AddRowVector(mat.Mul(input, l.weights), l.biases)
	a = l.activation.Forward(z)
	return z, a
}

func newLayer(weights, biases *mat.Mat[float32], act Activation) (*layer, error) {
	if weights == nil || biases == nil {
		return nil, fmt.Errorf("weights or biases are nil")
	}
	wRows, wCols := weights.Dims()
	bRows, bCols := biases.Dims()
	if wRows == 0 || wCols == 0 || bRows == 0 || bCols == 0 {
		return nil, fmt.Errorf("weights or biases have zero dimensions")
	}
	if wCols != bCols {
		return nil, fmt.Errorf("N of weights is not equal to N of biases")
	}
	if bRows != 1 {
		return nil, fmt.Errorf("there is more than one set of biases")
	}

	return &layer{
		weights:    weights,
		biases:     biases,
		activation: act,
	}, nil
}

func newRandomLayer(config *LayerConfig, r *rand.Rand) (*layer, error) {
	weights, err := randomMatrix(config.InputSize, config.NeuronCount, config.InitType, r)
	if err != nil {
		return nil, err
	}
	biases := mat.Zeros[float32](1, config.NeuronCount)
	return newLayer(weights, biases, config.Activation)
}
