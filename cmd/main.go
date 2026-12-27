package main

import (
	"fmt"
	"log"
	"time"

	"github.com/lattots/nnfs_go/pkg/neural_net"
	"github.com/lattots/nnfs_go/pkg/util"
)

const (
	learningDataFilename = "./data/mnist_train.csv"
	testingDataFilename  = "./data/mnist_test.csv"
)

func main() {
	trainSet, err := util.LoadDataset(learningDataFilename, 10)
	if err != nil {
		log.Fatal(err)
	}

	testSet, err := util.LoadDataset(testingDataFilename, 10)
	if err != nil {
		log.Fatal(err)
	}

	trainLoader := util.NewLoader(trainSet, 32, true)
	testLoader := util.NewLoader(testSet, 32, false)

	_, inputSize := trainSet.Inputs.Dims()
	inputLayerConfig := &neuralnet.LayerConfig{InputSize: inputSize, NeuronCount: 128, Activation: neuralnet.ReLUActivation{}, InitType: neuralnet.He}
	firstHiddenConfig := &neuralnet.LayerConfig{NeuronCount: 64, Activation: neuralnet.ReLUActivation{}, InitType: neuralnet.He}
	secondHiddenConfig := &neuralnet.LayerConfig{NeuronCount: 32, Activation: neuralnet.ReLUActivation{}, InitType: neuralnet.He}
	outputLayerConfig := &neuralnet.LayerConfig{NeuronCount: 10, Activation: neuralnet.SoftmaxActivation{}, InitType: neuralnet.He}

	nnConfig := neuralnet.Config{
		PrintStatus:  true,
		NumEpochs:    4,
		LearningRate: 0.1,
		Loss:         neuralnet.CrossEntropy{},
		LayerConfigs: []*neuralnet.LayerConfig{
			inputLayerConfig,
			firstHiddenConfig,
			secondHiddenConfig,
			outputLayerConfig,
		},
	}

	net, err := neuralnet.NewNet(nnConfig)
	if err != nil {
		log.Fatal(err)
	}

	start := time.Now()
	err = net.Train(trainLoader)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("Training took", time.Since(start))

	successRate, err := net.Evaluate(testLoader)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Test complete with success rate of %.1f %%\n", successRate*100)
}
