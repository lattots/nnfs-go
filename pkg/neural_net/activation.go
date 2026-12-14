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
	data := make([]float32, z.M*z.N)
	for i := range z.M {
		src := z.Data[i*z.Stride : i*z.Stride+z.N]
		softmaxInto(data[i*z.N:(i+1)*z.N], src)
	}
	return &mat.Mat[float32]{M: z.M, N: z.N, Stride: z.N, Data: data}
}

func (SoftmaxActivation) Backward(_, a, dA *mat.Mat[float32]) *mat.Mat[float32] {
	dZ := make([]float32, a.M*a.N)
	for i := range a.M {
		ar := a.Data[i*a.Stride : i*a.Stride+a.N]
		dr := dA.Data[i*dA.Stride : i*dA.Stride+a.N]
		var s float32
		for j := range ar {
			s += dr[j] * ar[j]
		}
		out := dZ[i*a.N : (i+1)*a.N]
		for j := range ar {
			out[j] = ar[j] * (dr[j] - s)
		}
	}
	return &mat.Mat[float32]{M: a.M, N: a.N, Stride: a.N, Data: dZ}
}

type (
	ReLUActivation    struct{}
	SigmoidActivation struct{}
)

func (ReLUActivation) Forward(z *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.Map(z, reLU)
}

func (ReLUActivation) Backward(z, _, dA *mat.Mat[float32]) *mat.Mat[float32] {
	dZ, err := mat.Mul(dA, mat.Map(z, reLUPrime))
	if err != nil {
		panic(err)
	}
	return dZ
}

func (SigmoidActivation) Forward(z *mat.Mat[float32]) *mat.Mat[float32] {
	return mat.Map(z, sigmoid)
}

func (SigmoidActivation) Backward(_, a, dA *mat.Mat[float32]) *mat.Mat[float32] {
	dZ, err := mat.Mul(dA, mat.Map(a, func(v float32) float32 { return v * (1 - v) }))
	if err != nil {
		panic(err)
	}
	return dZ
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
