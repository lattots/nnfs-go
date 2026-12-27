package neuralnet

import (
	"fmt"
	"math"

	"github.com/lattots/gonum/mat"
)

type Loss interface {
	Value(a, y *mat.Mat[float32]) (float32, error)
	Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error)
}

const probEps = 1e-7

type CrossEntropy struct{}

func (CrossEntropy) Value(a, y *mat.Mat[float32]) (float32, error) {
	aM, aN := a.Dims()
	yM, yN := y.Dims()
	if aM != yM || aN != yN {
		return 0, fmt.Errorf("shape mismatch: a %dx%d, y %dx%d", aM, aN, yM, yN)
	}
	aData, aStride := a.RawData()
	yData, yStride := y.RawData()
	var sum float64
	for i := range aM {
		ar := aData[i*aStride : i*aStride+aN]
		yr := yData[i*yStride : i*yStride+yN]
		for j := range ar {
			if yr[j] != 0 {
				sum -= float64(yr[j]) * math.Log(float64(max(ar[j], probEps)))
			}
		}
	}
	return float32(sum / float64(aM)), nil // mean over the batch
}

func (CrossEntropy) Gradient(a, y *mat.Mat[float32]) (*mat.Mat[float32], error) {
	aM, aN := a.Dims()
	yM, yN := y.Dims()
	if aM != yM || aN != yN {
		return nil, fmt.Errorf("shape mismatch: a %dx%d, y %dx%d", aM, aN, yM, yN)
	}
	aData, aStride := a.RawData()
	yData, yStride := y.RawData()
	res := mat.Zeros[float32](aM, aN)
	g, _ := res.RawData() // compact: stride == aN
	for i := range aM {
		ar := aData[i*aStride : i*aStride+aN]
		yr := yData[i*yStride : i*yStride+yN]
		for j := range ar {
			g[i*aN+j] = -yr[j] / max(ar[j], probEps) // per sample, no batch division
		}
	}
	return res, nil
}
