package neuralnet

import (
	"fmt"
	"math/rand"

	"github.com/lattots/gonum/mat"

	"github.com/lattots/nnfs_go/pkg/util"
)

type Net struct {
	config Config
	layers []*layer
}

func NewNet(config Config) (*Net, error) {
	if config.Loss == nil {
		return nil, fmt.Errorf("loss can't be nil")
	}
	if len(config.LayerConfigs) == 0 {
		return nil, fmt.Errorf("no layer configs")
	}
	for i, l := range config.LayerConfigs {
		if l == nil {
			return nil, fmt.Errorf("layer %d: configuration is nil", i)
		}
		if l.Activation == nil {
			return nil, fmt.Errorf("layer %d: activation is nil", i)
		}
	}
	net := &Net{config: config}
	seed := rand.Int()
	if seed == 0 { // seed can't be 0
		seed = 1
	}
	if config.Seed != 0 {
		seed = config.Seed
	}
	err := net.initRandom(seed)
	if err != nil {
		return nil, err
	}
	return net, nil
}

type Config struct {
	NumEpochs    int
	LearningRate float32
	Loss         Loss

	Seed int

	LayerConfigs []*LayerConfig
}

func (n *Net) initRandom(seed int) error {
	if n.config.LayerConfigs[0].InputSize == 0 {
		return fmt.Errorf("input size of first layer can't be zero")
	}

	if seed == 0 {
		return fmt.Errorf("random seed can't be 0")
	}

	// Single random source for all layers.
	r := rand.New(rand.NewSource(int64(seed)))

	n.layers = make([]*layer, len(n.config.LayerConfigs))

	var err error
	for i := range n.config.LayerConfigs {
		conf := *n.config.LayerConfigs[i]

		if conf.InputSize == 0 {
			conf.InputSize = n.config.LayerConfigs[i-1].NeuronCount
		}
		n.layers[i], err = newRandomLayer(&conf, r)
		if err != nil {
			return err
		}
	}

	return nil
}

func (n *Net) Train(loader *util.DataLoader) error {
	for epoch := range n.config.NumEpochs {
		loader.Reset()

		totalLoss := float32(0.0)

		for loader.HasNext() {
			xBatch, yBatch := loader.NextBatch()

			zs, activations, err := n.forward(xBatch)
			if err != nil {
				return fmt.Errorf("forward pass: %w", err)
			}

			out := activations[len(activations)-1]

			loss, err := n.config.Loss.Value(out, yBatch)
			if err != nil {
				return fmt.Errorf("calculating loss: %w", err)
			}
			totalLoss += loss

			if err = n.backward(yBatch, zs, activations); err != nil {
				return fmt.Errorf("backward pass: %w", err)
			}
		}

		fmt.Printf("Epoch: %d, Avg Loss: %.4f\n", epoch, totalLoss/float32(loader.NumBatches()))
	}
	return nil
}

func (n *Net) forward(x *mat.Mat[float32]) (zs, as []*mat.Mat[float32], err error) {
	as = []*mat.Mat[float32]{x} // as[i] is layer i's input, as[i+1] its output

	for i, layer := range n.layers {
		z, a, err := layer.forward(as[i])
		if err != nil {
			return nil, nil, fmt.Errorf("forward for layer %d: %w", i, err)
		}
		zs = append(zs, z)
		as = append(as, a)
	}

	return zs, as, nil
}

func (n *Net) backward(y *mat.Mat[float32], zs, as []*mat.Mat[float32]) error {
	last := len(n.layers) - 1 // Output layer index

	// Output layer loss gradient
	out := as[last+1] // Network output, (as[0] is x)
	dA, err := n.config.Loss.Gradient(out, y)
	if err != nil {
		return fmt.Errorf("loss gradient: %w", err)
	}

	step := n.config.LearningRate / float32(as[0].M) // Divide LR by batch size

	for i := last; i >= 0; i-- {
		l := n.layers[i]

		dZ := l.activation.Backward(zs[i], as[i+1], dA) // Again as is shifted by 1 compared to zs

		// Calculate new gradient for next iteration
		if i > 0 {
			dA, err = mat.Dot(dZ, mat.T(l.weights))
			if err != nil {
				return fmt.Errorf("layer %d: propagating gradient: %w", i, err)
			}
		}

		// Update layer parameters
		wGradient, err := mat.Dot(mat.T(as[i]), dZ)
		if err != nil {
			return fmt.Errorf("layer %d: weight gradient: %w", i, err)
		}
		l.weights = mat.Subtract(l.weights, mat.Scale(wGradient, step))
		l.biases = mat.Subtract(l.biases, mat.Scale(mat.SumRows(dZ), step))
	}

	return nil
}

func (n *Net) Predict(x *mat.Mat[float32]) (*mat.Mat[float32], error) {
	_, as, err := n.forward(x)
	if err != nil {
		return nil, fmt.Errorf("forward neural net: %w", err)
	}
	return as[len(as)-1], nil
}

// Evaluate returns an accuracy score by running batch predictions through the provided DataLoader.
func (n *Net) Evaluate(loader *util.DataLoader) (float32, error) {
	loader.Reset()

	var correct int
	var totalSamples int

	for loader.HasNext() {
		xBatch, yBatch := loader.NextBatch()

		outputBatch, err := n.Predict(xBatch)
		if err != nil {
			return 0, fmt.Errorf("error making prediction: %w", err)
		}

		batchSize := xBatch.M
		numClasses := yBatch.N

		for i := range batchSize {
			// Find argmax for predicted probabilities
			predIdx := 0
			maxPredVal := outputBatch.Data[i*numClasses]

			// Find argmax for target one-hot vector
			targetIdx := 0
			maxTargetVal := yBatch.Data[i*numClasses]

			for j := 1; j < numClasses; j++ {
				pVal := outputBatch.Data[i*numClasses+j]
				if pVal > maxPredVal {
					maxPredVal = pVal
					predIdx = j
				}

				tVal := yBatch.Data[i*numClasses+j]
				if tVal > maxTargetVal {
					maxTargetVal = tVal
					targetIdx = j
				}
			}

			if predIdx == targetIdx {
				correct++
			}
		}

		totalSamples += batchSize
	}

	if totalSamples == 0 {
		return 0, fmt.Errorf("loader provided zero samples for evaluation")
	}

	return float32(correct) / float32(totalSamples), nil
}
