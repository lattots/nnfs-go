package neuralnet

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/lattots/gonum/mat"
)

type InitializationType int

const (
	Xavier InitializationType = iota
	He
)

func randomMatrix(m, n int, initType InitializationType, r *rand.Rand) (*mat.Mat[float32], error) {
	switch initType {
	case Xavier:
		return xavierInitialization(m, n, r)
	case He:
		return heInitialization(m, n, r)
	default:
		return nil, fmt.Errorf("invalid initialization type")
	}
}

func xavierInitialization(rows, cols int, r *rand.Rand) (*mat.Mat[float32], error) {
	limit := float32(math.Sqrt(6.0 / float64(rows+cols)))
	return randomMatrixWithRange(rows, cols, -limit, limit, r)
}

func heInitialization(rows, cols int, r *rand.Rand) (*mat.Mat[float32], error) {
	stddev := float32(math.Sqrt(2.0 / float64(rows)))
	return randomMatrixWithStandardDeviation(rows, cols, stddev, r)
}

func randomMatrixWithRange(rows, cols int, min, max float32, r *rand.Rand) (*mat.Mat[float32], error) {
	data := make([][]float32, rows)
	for i := range rows {
		data[i] = make([]float32, cols)
		for j := range cols {
			data[i][j] = min + (max-min)*r.Float32()
		}
	}
	return mat.New(data)
}

func randomMatrixWithStandardDeviation(rows, cols int, stddev float32, r *rand.Rand) (*mat.Mat[float32], error) {
	data := make([][]float32, rows)
	for i := range rows {
		data[i] = make([]float32, cols)
		for j := range cols {
			data[i][j] = float32(r.NormFloat64()) * stddev // Use normal distribution
		}
	}
	return mat.New(data)
}
