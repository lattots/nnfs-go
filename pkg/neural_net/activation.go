package neuralnet

import (
	"math"

	"github.com/lattots/gonum/mat"
)

type Activation interface {
	Forward(z *mat.Mat[float32]) *mat.Mat[float32]
	Backward(z, a, dA *mat.Mat[float32]) *mat.Mat[float32]
}

type SoftmaxActivation struct{}

// softmaxInto writes softmax(x) into dst. dst and x must have the same length.
// dst may be the same slice as x (in-place softmax).
func softmaxInto(dst, x []float32) {
	if len(x) == 0 {
		return
	}

	maxVal := x[0]
	for _, v := range x[1:] {
		if v > maxVal {
			maxVal = v
		}
	}

	var sum float64
	for i, v := range x {
		e := math.Exp(float64(v - maxVal))
		dst[i] = float32(e)
		sum += e
	}

	inv := 1.0 / sum
	for i := range dst {
		dst[i] = float32(float64(dst[i]) * inv)
	}
}

func (SoftmaxActivation) Forward(z *mat.Mat[float32]) *mat.Mat[float32] {
	zM, zN := z.Dims()
	zData, zStride := z.RawData()
	res := mat.Zeros[float32](zM, zN)
	data, _ := res.RawData() // compact: stride == zN
	for i := range zM {
		src := zData[i*zStride : i*zStride+zN]
		softmaxInto(data[i*zN:(i+1)*zN], src)
	}
	return res
}

func (SoftmaxActivation) Backward(_, a, dA *mat.Mat[float32]) *mat.Mat[float32] {
	aM, aN := a.Dims()
	aData, aStride := a.RawData()
	dAData, dAStride := dA.RawData()
	res := mat.Zeros[float32](aM, aN)
	dZ, _ := res.RawData() // compact: stride == aN
	for i := range aM {
		ar := aData[i*aStride : i*aStride+aN]
		dr := dAData[i*dAStride : i*dAStride+aN]
		var s float32
		for j := range ar {
			s += dr[j] * ar[j]
		}
		out := dZ[i*aN : (i+1)*aN]
		for j := range ar {
			out[j] = ar[j] * (dr[j] - s)
		}
	}
	return res
}

type (
	ReLUActivation    struct{}
	SigmoidActivation struct{}
)

func (ReLUActivation) Forward(z *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.Map(z, reLU)
}

func (ReLUActivation) Backward(z, _, dA *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.MulElem(dA, mat.Map(z, reLUPrime))
}

func (SigmoidActivation) Forward(z *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.Map(z, sigmoid)
}

func (SigmoidActivation) Backward(_, a, dA *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.MulElem(dA, mat.Map(a, func(v float32) float32 { return v * (1 - v) }))
}

func sigmoid(x float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-x))))
}

func reLU(x float32) float32 {
	if x < 0 {
		return 0
	}
	return x
}

func reLUPrime(x float32) float32 {
	if x > 0 {
		return 1
	}
	return 0
}
